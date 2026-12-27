include("adaptive_maxwell_moments.jl")

struct _AdaptiveMaxwellLevel
    level::Int
    subdivisions::Int
    leaves::Vector{Int}
    faces::Vector{Int}
    frequency_bound::_CompositeQ
    moments::Union{Nothing,_AdaptiveMaxwellMoments}
end

const _AdaptiveMaxwellMultirateWork = @NamedTuple{
    initial::_CompositeQ,
    exact_final::_CompositeQ,
    stored_final::_CompositeQ,
    splitting::_CompositeQ,
    rounding::_CompositeQ,
}

struct _AdaptiveMaxwellMultirateStep{T}
    electric::Vector{T}
    magnetic::Vector{T}
    work::_AdaptiveMaxwellMultirateWork
end

const _AdaptiveMaxwellMacroClock{T} = NamedTuple{(:time, :step, :finest_step),Tuple{T,Int,Int}}

const _AdaptiveMaxwellRemeshWork = @NamedTuple{
    before::_CompositeQ,
    transferred::_CompositeQ,
    corrected::_CompositeQ,
    stored::_CompositeQ,
}

struct _AdaptiveMaxwellRetiming{T}
    refinements::Tuple
    clock::_AdaptiveMaxwellMacroClock{T}
    fast_dt::T
    substeps::Int
    work::_AdaptiveMaxwellRemeshWork
end

mutable struct _AdaptiveMaxwellMultirateSource
    charge::Vector{_CompositeQ}
    impulse::Union{Nothing,Vector{_CompositeQ}}
    last_work::_CompositeQ
    total_work::_CompositeQ
end

struct _AdaptiveMaxwellSourceRegrid{T}
    first_transfer::Int
    electric::Vector{T}
    magnetic::Vector{T}
    latest::Union{Nothing,_AdaptiveMaxwellMultirateStep{T}}
    source::_AdaptiveMaxwellMultirateSource
    splitting_work::_CompositeQ
    rounding_work::_CompositeQ
end

struct _AdaptiveMaxwellHierarchyChanges{T}
    origin::NamedTuple
    entries::Vector{_AdaptiveMaxwellRetiming{T}}
    opening_electric::Vector{T}
    opening_magnetic::Vector{T}
    mesh_work::_CompositeQ
    source_opening::Union{Nothing,_AdaptiveMaxwellSourceRegrid{T}}
end

include("adaptive_maxwell_partition.jl")

struct _AMRMaxwellPending
    completed::Int
    opening_e::Vector{_CompositeQ}
    opening_b::Vector{_CompositeQ}
    displacement::Vector{_CompositeQ}
    flux::Vector{_CompositeQ}
    transition::Union{Nothing,NamedTuple}
    opening_work::_CompositeQ
end

"""
    AdaptiveMaxwellMultirate(topology; dt, c=1, permittivity=nothing,
                             permeability=nothing, max_substeps=1024, sourced=false,
                             partitions=nothing, leaf_costs=nothing,
                             split=:leaf, metric=:standard)

Source-free adaptive Maxwell with synchronized fields at a fixed macro interval
`dt`. Each refinement level owns its local magnetic Hodge contributions and
uses a dyadic kick interval. A common constitutive solve supplies Faraday drift
on the finest clock. A symmetric split advances the original spatial Maxwell
operator and retains the bulk electric and magnetic Gauss quantities in exact
candidate arithmetic. With `sourced=true`, an optional `AdaptiveYeeCurrent`
supplies a charge-conserving macro impulse in two symmetric half kicks.
Use `init!`, `step_maxwell!` and `adaptive_maxwell_diagnostics` for the
completed macro state. `regrid!` transfers fields and any prescribed charge
at a completed boundary.
With `partitions`, the shared-memory CPU kernel groups leaves and cochain rows
into independent work owners. `leaf_costs` adds a scheduling estimate per leaf.
`repartition_maxwell!(model, count; leaf_costs)` changes the live work layout.

On fixed, locally numbered meshes with scalar media, `split=:parent_moments`
moves each refined parent's constant magnetic intensity to its slower clock.
This preserves uniform vacuum fields across levels. The optional spatial
`metric=:slab_moments` uses the same forms as `AdaptiveMaxwellVacuum`.
Both options require fixed topology and matching restart policies.
"""
mutable struct AdaptiveMaxwellMultirate{T<:Union{Float32,Float64}}
    _field::AdaptiveMaxwellVacuum{T}
    _levels::Vector{_AdaptiveMaxwellLevel}
    const dt::T
    _fast_dt::T
    _substeps::Int
    const _max_substeps::Int
    const _source::Union{Nothing,_AdaptiveMaxwellMultirateSource}
    initial_energy::_CompositeQ
    splitting_work::_CompositeQ
    rounding_work::_CompositeQ
    _latest::Union{Nothing,_AdaptiveMaxwellMultirateStep{T}}
    _hierarchy_changes::Union{Nothing,_AdaptiveMaxwellHierarchyChanges{T}}
    _partition::Union{Nothing,_AdaptiveMaxwellPartition{T}}
    _pending::Union{Nothing,_AMRMaxwellPending}
    const _busy::Threads.Atomic{Bool}

    function AdaptiveMaxwellMultirate(
        field::AdaptiveMaxwellVacuum{T},
        levels::Vector{_AdaptiveMaxwellLevel},
        dt::T,
        fast_dt::T,
        substeps::Int,
        limit::Int,
        source::Union{Nothing,_AdaptiveMaxwellMultirateSource},
        partition::Union{Nothing,_AdaptiveMaxwellPartition{T}},
    ) where {T}
        z = zero(_CompositeQ)
        return new{T}(
            field,
            levels,
            dt,
            fast_dt,
            substeps,
            limit,
            source,
            z,
            z,
            z,
            nothing,
            nothing,
            partition,
            nothing,
            Threads.Atomic{Bool}(false),
        )
    end
end

function _amr_maxwell_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("adaptive Maxwell multirate already has an active operation"))
    return nothing
end

_amr_maxwell_release(st) = (Threads.atomic_xchg!(st._busy, false); nothing)

function _amr_maxwell_frequency_bound(field, faces)
    hodge, topology = field._hodge, field.topology
    electric, inverse_bound = _ayh_cfl_electric(hodge.electric)
    magnetic, magnetic_bound = _ayh_cfl_magnetic(hodge.magnetic)
    rows = Dict{Int,_CompositeQ}()
    for f in faces
        boundary = topology.faces[f].edges
        active = count(pair -> hodge.free_edges[pair.first], boundary)
        weight = active * magnetic[f]
        for (e, _) in boundary
            hodge.free_edges[e] || continue
            rows[e] = get(rows, e, zero(_CompositeQ)) + weight
        end
    end
    bound = maximum((row / electric[e] for (e, row) in rows); init = zero(_CompositeQ))
    return field._speed_squared * inverse_bound * magnetic_bound * bound
end

function _amr_maxwell_levels(field, maximum_substeps, split)
    leaves = Dict{Int,Vector{Int}}()
    for (i, (level, _)) in enumerate(field.topology.addresses)
        push!(get!(() -> Int[], leaves, level), i)
    end
    levels = sort!(collect(keys(leaves)))
    largest = big(1) << (last(levels) - first(levels))
    largest <= maximum_substeps ||
        throw(ArgumentError("adaptive Maxwell multirate schedule exceeds max_substeps"))
    magnetic = field._hodge.magnetic
    transfers = if split === :parent_moments
        [_amr_maxwell_parent_moments(field, level) for level in levels]
    else
        nothing
    end
    full_bound =
        transfers === nothing ? zero(_CompositeQ) :
        _amv_frequency_bound(field.topology, field._hodge, field._speed_squared)
    return map(eachindex(levels)) do i
        level = levels[i]
        cells = leaves[level]
        support = Set{Int}()
        for leaf in cells
            union!(support, magnetic.blocks[leaf].entities)
        end
        faces = sort!(collect(support))
        subdivisions = 1 << (level - first(levels))
        bound = _amr_maxwell_frequency_bound(field, faces)
        moments = if transfers === nothing
            nothing
        else
            bound = _amr_maxwell_moment_bound(field, transfers[i], bound, full_bound)
            previous = i == 1 ? _AdaptiveMaxwellMoment[] : transfers[i-1]
            _AdaptiveMaxwellMoments(transfers[i], previous)
        end
        _AdaptiveMaxwellLevel(level, subdivisions, cells, faces, bound, moments)
    end
end

function _amr_maxwell_schedule(field::AdaptiveMaxwellVacuum{T}, dt, limit, split = :leaf) where {T}
    split === :leaf ||
        split === :parent_moments ||
        throw(ArgumentError("adaptive Maxwell split must be :leaf or :parent_moments"))
    if split === :parent_moments
        field.topology.legacy_numbering &&
            throw(ArgumentError("adaptive Maxwell parent moments require local numbering"))
        _amv_fan_medium(field) &&
            throw(ArgumentError("adaptive Maxwell parent moments require scalar media"))
    end
    levels = _amr_maxwell_levels(field, limit, split)
    h = _require_finite_positive_real("adaptive Maxwell macro duration", dt, T)
    exact = _exact_rational(h)
    substeps = last(levels).subdivisions
    fast = _from_exact(T, exact / substeps)
    fast > 0 && _exact_rational(fast) * substeps == exact && fast < maxwell_cfl(field) ||
        throw(ArgumentError("multirate Maxwell needs a represented finest interval below CFL"))
    for band in levels
        exact^2 * band.frequency_bound < 4 * big(band.subdivisions)^2 ||
            throw(ArgumentError("Maxwell kick interval exceeds the bound at level $(band.level)"))
    end
    return levels, h, fast, substeps
end

function AdaptiveMaxwellMultirate(
    topology::AdaptiveYeeTopology{T};
    dt::Real,
    c = 1,
    permittivity = nothing,
    permeability = nothing,
    max_substeps = 1024,
    sourced::Bool = false,
    partitions::Union{Nothing,Integer} = nothing,
    leaf_costs = nothing,
    split = :leaf,
    metric = :standard,
) where {T}
    limit = _require_positive_intlike("adaptive Maxwell max_substeps", max_substeps)
    field = AdaptiveMaxwellVacuum(topology; c, permittivity, permeability, metric)
    levels, h, fast, substeps = _amr_maxwell_schedule(field, dt, limit, split)
    z = zero(_CompositeQ)
    source = if sourced
        _AdaptiveMaxwellMultirateSource(fill(z, length(field.topology.vertices)), nothing, z, z)
    else
        nothing
    end
    partition = if partitions === nothing
        leaf_costs === nothing ||
            throw(ArgumentError("adaptive Maxwell leaf costs require a partition policy"))
        nothing
    else
        _amrp_partition(field, partitions, leaf_costs)
    end
    return AdaptiveMaxwellMultirate(field, levels, h, fast, substeps, limit, source, partition)
end

function _amr_maxwell_kick!(field, displacement, b, band, scratch, h, partition = nothing)
    moments = band.moments
    if moments !== nothing
        # Cross-group parent rows are applied once before launching any
        # parallel leaf work. Both transfers read the same magnetic flux.
        coefficient = h * field._speed_squared
        _amr_maxwell_moment_kick!(displacement, b, moments.added, coefficient)
        _amr_maxwell_moment_kick!(displacement, b, moments.removed, -coefficient)
    end
    partition === nothing || return _amrp_kick!(partition, field, displacement, b, band, h)
    magnetic = field._hodge.magnetic
    dual, average, correction = scratch
    z = zero(_CompositeQ)
    for f in band.faces
        dual[f] = z
    end
    for leaf in band.leaves
        _ayh_add_leaf!(dual, magnetic, b, leaf, average, correction)
    end
    coefficient = h * field._speed_squared
    for f in band.faces
        iszero(dual[f]) && continue
        impulse = coefficient * dual[f]
        for (e, sign) in field.topology.faces[f].edges
            field._hodge.free_edges[e] && (displacement[e] += sign * impulse)
        end
    end
    return nothing
end

function _amr_maxwell_drift!(field, displacement, b, h, partition = nothing)
    partition === nothing || return _amrp_drift!(partition, field, displacement, b, h)
    electric = _ayh_inverse(field._hodge, displacement)
    for (i, face) in enumerate(field.topology.faces)
        b[i] -= h * _ayt_incidence_sum(face.edges, electric)
    end
    return nothing
end

function _amr_maxwell_split!(
    field,
    levels,
    level,
    displacement,
    b,
    scratch,
    h,
    repeats,
    partition = nothing,
)
    band = levels[level]
    half = h / 2
    _amr_maxwell_kick!(field, displacement, b, band, scratch, half, partition)
    for interval = 1:repeats
        if level == length(levels)
            _amr_maxwell_drift!(field, displacement, b, h, partition)
        else
            faster = levels[level+1].subdivisions ÷ band.subdivisions
            _amr_maxwell_split!(
                field,
                levels,
                level + 1,
                displacement,
                b,
                scratch,
                h / faster,
                faster,
                partition,
            )
        end
        # Adjacent half kicks share the same magnetic cochain and combine exactly.
        _amr_maxwell_kick!(
            field,
            displacement,
            b,
            band,
            scratch,
            interval == repeats ? half : h,
            partition,
        )
    end
    return nothing
end

_amr_maxwell_magnetic_energy(field, b) =
    field._speed_squared * _ayh_square(field._hodge.magnetic, b) / 2

function _amr_maxwell_energy(field, e, b)
    electric = _ayh_square(field._hodge.electric, e) / 2
    return electric + _amr_maxwell_magnetic_energy(field, b)
end

function _amr_maxwell_current_kick!(
    field,
    displacement,
    electric,
    half_impulse,
    partition = nothing,
)
    hodge = field._hodge
    before = _ayh_dot(electric, displacement) / 2
    if partition === nothing
        for i in eachindex(displacement)
            hodge.free_edges[i] && (displacement[i] -= half_impulse[i])
        end
    else
        _amrp_current!(partition, hodge.free_edges, displacement, half_impulse)
    end
    closing = _amr_maxwell_inverse(hodge, displacement, partition)
    work = sum(eachindex(electric); init = zero(_CompositeQ)) do i
        half_impulse[i] * (electric[i] + closing[i]) / 2
    end
    before - _ayh_dot(closing, displacement) / 2 == work ||
        throw(ArgumentError("adaptive Maxwell half-current work differs from electric energy"))
    return closing, work
end

_amr_maxwell_inverse(hodge, values, ::Nothing) = _ayh_inverse(hodge, values)
_amr_maxwell_inverse(hodge, values, partition::_AdaptiveMaxwellPartition) =
    _amrp_inverse(partition, hodge, values)

_amr_maxwell_displacement(field, electric, ::Nothing) = _ayh_apply(field._hodge.electric, electric)
_amr_maxwell_displacement(field, electric, partition::_AdaptiveMaxwellPartition) =
    _amrp_apply(partition, partition.electric, field._hodge.electric, electric)

_amr_maxwell_charge(field, displacement, ::Nothing) = _amv_electric_charge(field, displacement)
_amr_maxwell_charge(field, displacement, partition::_AdaptiveMaxwellPartition) =
    _amrp_charge(partition, displacement)

_amr_maxwell_magnetic_energy(field, b, ::Nothing) = _amr_maxwell_magnetic_energy(field, b)
function _amr_maxwell_magnetic_energy(field, b, partition::_AdaptiveMaxwellPartition)
    dual = _amrp_apply(partition, partition.magnetic, field._hodge.magnetic, b)
    return field._speed_squared * _ayh_dot(b, dual) / 2
end

_amr_maxwell_candidate(st::AdaptiveMaxwellMultirate, e, b, source = nothing) =
    _amr_maxwell_candidate(st._field, st._levels, st.dt, e, b, source; partition = st._partition)

function _amr_maxwell_candidate(
    field::AdaptiveMaxwellVacuum{T},
    levels,
    dt,
    e,
    b,
    source = nothing;
    partition = nothing,
) where {T}
    opening_displacement = _amr_maxwell_displacement(field, e, partition)
    displacement, flux = copy(opening_displacement), copy(b)
    z = zero(_CompositeQ)
    scratch = partition === nothing ? (fill(z, length(b)), fill(z, 3), fill(z, 3)) : nothing
    duration = _exact_rational(dt)
    half_impulse = source === nothing || source.impulse === nothing ? nothing : source.impulse / 2
    source_work = z
    if half_impulse !== nothing
        _, source_work = _amr_maxwell_current_kick!(field, displacement, e, half_impulse, partition)
    end
    _amr_maxwell_split!(field, levels, 1, displacement, flux, scratch, duration, 1, partition)
    return _amr_maxwell_finish(
        field,
        e,
        b,
        opening_displacement,
        displacement,
        flux,
        source,
        source_work,
        half_impulse,
        partition,
    )
end

function _amr_maxwell_finish(
    field::AdaptiveMaxwellVacuum{T},
    e,
    b,
    opening_displacement::Vector{_CompositeQ},
    displacement,
    flux,
    source,
    source_work,
    half_impulse,
    partition,
) where {T}
    topology, hodge = field.topology, field._hodge
    z = zero(_CompositeQ)
    field_e = _amr_maxwell_inverse(hodge, displacement, partition)
    if half_impulse !== nothing
        field_e, closing_work =
            _amr_maxwell_current_kick!(field, displacement, field_e, half_impulse, partition)
        source_work += closing_work
    end
    _amv_pec(hodge, field_e, flux)
    closing_displacement = _amr_maxwell_displacement(field, field_e, partition)::Vector{_CompositeQ}
    charge = _amr_maxwell_charge(field, closing_displacement - opening_displacement, partition)
    expected = if half_impulse === nothing
        nothing
    else
        source !== nothing &&
            source.charge isa AbstractVector{_CompositeQ} &&
            source.opening isa AbstractVector{_CompositeQ} ||
            throw(ArgumentError("adaptive Maxwell current requires both nodal charges"))
        source.charge - source.opening
    end
    bulk_balanced = all(eachindex(charge)) do i
        !hodge.free_vertices[i] || charge[i] == (expected === nothing ? z : expected[i])
    end
    bulk_balanced && all(iszero, adaptive_yee_divergence(topology, flux - b)) ||
        throw(ArgumentError("adaptive multirate Maxwell split changed a Gauss constraint"))

    electric, magnetic = _amv_materialize(T, field_e), _amv_materialize(T, flux)
    stored_e, stored_b = _amv_fields(field, electric, magnetic)
    initial =
        _ayh_dot(e, opening_displacement) / 2 + _amr_maxwell_magnetic_energy(field, b, partition)
    exact_electric = _ayh_dot(field_e, closing_displacement) / 2
    exact_final = exact_electric + _amr_maxwell_magnetic_energy(field, flux, partition)
    stored_final = if partition === nothing
        _amr_maxwell_energy(field, stored_e, stored_b)
    else
        stored_d = _amr_maxwell_displacement(field, stored_e, partition)
        _ayh_dot(stored_e, stored_d) / 2 + _amr_maxwell_magnetic_energy(field, stored_b, partition)
    end
    work = _AdaptiveMaxwellMultirateWork((
        initial,
        exact_final,
        stored_final,
        exact_final - initial + source_work,
        stored_final - exact_final,
    ))
    return (; electric, magnetic, work, source_work)
end

function _amr_maxwell_clock(st)
    field = st._field
    _amv_storage(field)
    st._partition === nothing ||
        st._partition.topology === field.topology ||
        throw(ArgumentError("adaptive Maxwell partition belongs to a different active topology"))
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    count, remainder = divrem(field.step, st._substeps)
    completed =
        iszero(count) ? st._latest === nothing :
        st._latest !== nothing && isequal(field.last_dt, st._fast_dt)
    iszero(remainder) && completed ||
        throw(ArgumentError("adaptive Maxwell clock is outside a completed macro boundary"))
    local_clock = (time = field.time, step = count, finest_step = field.step)
    history = st._hierarchy_changes
    history === nothing && return local_clock
    base = last(history.entries).clock
    return _amr_maxwell_segment_clock(base, st._fast_dt, st._substeps, count)
end

function _amr_maxwell_initialize!(st::AdaptiveMaxwellMultirate{T}, e, b, charge) where {T}
    _amr_require_synchronized(st)
    field, source = st._field, st._source
    stored_e, stored_b = _amv_materialize(T, e), _amv_materialize(T, b)
    represented_e, represented_b = _amv_fields(field, stored_e, stored_b)
    z = zero(_CompositeQ)
    initial = _amr_maxwell_energy(field, represented_e, represented_b)
    nodal = if source === nothing
        charge === nothing || throw(ArgumentError("prescribed charge requires sourced=true"))
        nothing
    elseif charge === nothing
        _amv_electric_charge(field, _ayh_apply(field._hodge.electric, represented_e))
    else
        collect(_ams_charge(field.topology, charge))
    end
    _amv_publish!(field, stored_e, stored_b, zero(T), 0, zero(T), z)
    st.initial_energy, st.splitting_work, st.rounding_work, st._latest = initial, z, z, nothing
    st._hierarchy_changes = nothing
    if source !== nothing && nodal !== nothing
        source.charge, source.impulse, source.last_work, source.total_work = nodal, nothing, z, z
    end
    return st
end

function init!(
    st::AdaptiveMaxwellMultirate,
    electric::AbstractVector,
    magnetic::AbstractVector,
    charge::Union{Nothing,AbstractVector} = nothing,
)
    _amr_maxwell_acquire(st)
    try
        field = st._field
        _amv_storage(field)
        e, b = _amv_fields(field, electric, magnetic)
        return _amr_maxwell_initialize!(st, e, b, charge)
    finally
        _amr_maxwell_release(st)
    end
end

function init!(st::AdaptiveMaxwellMultirate, charge::AbstractVector; magnetic = nothing)
    _amr_maxwell_acquire(st)
    try
        field = st._field
        _amv_storage(field)
        st._source !== nothing || throw(ArgumentError("prescribed charge requires sourced=true"))
        q = _ams_charge(field.topology, charge)
        b =
            magnetic === nothing ? zeros(_CompositeQ, length(field.topology.faces)) :
            _ayt_values(magnetic, length(field.topology.faces))
        e = _ams_gauss_electric(field, q)
        _amv_pec(field._hodge, e, b)
        return _amr_maxwell_initialize!(st, e, b, q)
    finally
        _amr_maxwell_release(st)
    end
end

function _amr_maxwell_source_transition(st, current)
    source = st._source
    if source === nothing
        current === nothing || throw(ArgumentError("prescribed current requires sourced=true"))
        return nothing
    end
    opening = _ams_charge(st._field.topology, source.charge)
    partition = st._partition
    ending, impulse =
        partition === nothing ? _ams_transition(st, opening, current) :
        _amrp_source_transition(partition, st._field.topology, opening, current)
    if impulse !== nothing && all(iszero, impulse)
        impulse = nothing
    end
    return (opening = opening, charge = ending, impulse = impulse)
end

function _amr_maxwell_commit!(st, candidate, transition, time, next)
    field = st._field
    work = candidate.work
    source = st._source
    accepted_source_work = source === nothing ? zero(_CompositeQ) : source.total_work
    work.initial == _amr_maxwell_energy_ledger(st) - accepted_source_work ||
        throw(ArgumentError("adaptive Maxwell multirate opening energy changed; call init!"))
    latest = _AdaptiveMaxwellMultirateStep(copy(field.electric), copy(field.magnetic), work)
    splitting, rounding = st.splitting_work + work.splitting, st.rounding_work + work.rounding
    next_source = if transition === nothing
        nothing
    else
        charge = copy(transition.charge)
        impulse = transition.impulse === nothing ? nothing : copy(transition.impulse)
        (charge, impulse, candidate.source_work, accepted_source_work + candidate.source_work)
    end
    _amv_publish!(
        field,
        candidate.electric,
        candidate.magnetic,
        time,
        next,
        st._fast_dt,
        work.rounding,
    )
    st.splitting_work, st.rounding_work, st._latest = splitting, rounding, latest
    if next_source !== nothing
        reservoir = source::_AdaptiveMaxwellMultirateSource
        reservoir.charge, reservoir.impulse, reservoir.last_work, reservoir.total_work = next_source
    end
    return st
end

function step_maxwell!(
    st::AdaptiveMaxwellMultirate{T},
    dt::Real = st.dt,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
) where {T}
    _amr_maxwell_acquire(st)
    try
        field = st._field
        _amr_require_synchronized(st)
        clock = _amr_maxwell_clock(st)
        duration = _amv_duration(field, dt)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        transition = _amr_maxwell_source_transition(st, current)
        if iszero(duration)
            (transition === nothing || transition.impulse === nothing) ||
                throw(ArgumentError("nonzero adaptive Maxwell current needs a positive duration"))
            return st
        end
        isequal(duration, st.dt) ||
            throw(ArgumentError("adaptive Maxwell multirate requires its fixed macro duration"))
        next = Base.checked_add(field.step, st._substeps)
        time = _fixed_step_replayed_time(st._fast_dt, st._substeps, field.time)
        if st._hierarchy_changes !== nothing
            _amr_maxwell_segment_clock(clock, st._fast_dt, st._substeps, 1)
        end
        candidate = _amr_maxwell_candidate(st, e, b, transition)
        return _amr_maxwell_commit!(st, candidate, transition, time, next)
    finally
        _amr_maxwell_release(st)
    end
end

step_maxwell!(st::AdaptiveMaxwellMultirate, current::AdaptiveYeeCurrent) =
    step_maxwell!(st, st.dt, current)
step!(
    st::AdaptiveMaxwellMultirate,
    dt::Real = st.dt,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
) = step_maxwell!(st, dt, current)
step!(st::AdaptiveMaxwellMultirate, current::AdaptiveYeeCurrent) = step_maxwell!(st, current)

"""
    repartition_maxwell!(model::AdaptiveMaxwellMultirate, partitions; leaf_costs=nothing)

Reassign a synchronized adaptive Maxwell model's leaf and cochain work
owners on the current shared-memory topology. Optional nonnegative
`leaf_costs` augment the Hodge stencil-size estimate. Only publish
the new plan after its field and work admission checks pass.
"""
function repartition_maxwell!(
    st::AdaptiveMaxwellMultirate,
    partitions::Integer;
    leaf_costs = nothing,
)
    _amr_maxwell_acquire(st)
    try
        _amr_require_synchronized(st)
        _amr_maxwell_clock(st)
        field = st._field
        source_work = st._source === nothing ? zero(_CompositeQ) : st._source.total_work
        opening_energy = _amr_maxwell_energy_ledger(st) - source_work
        e, b = _amv_fields(field, field.electric, field.magnetic)
        candidate = _amrp_partition(field, partitions, leaf_costs)
        _amrp_admit_field(field, candidate, e, b) == opening_energy || throw(
            ArgumentError(
                "adaptive Maxwell ownership transfer differs from the accepted field work",
            ),
        )
        st._partition = candidate
        return st
    finally
        _amr_maxwell_release(st)
    end
end

"""Return detached synchronized fields, Gauss quantities and physical-energy changes."""
function adaptive_maxwell_diagnostics(st::AdaptiveMaxwellMultirate)
    _amr_maxwell_acquire(st)
    try
        field = st._field
        clock = _amr_maxwell_clock(st)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        displacement = _ayh_apply(field._hodge.electric, e)
        gauss = _amv_gauss_diagnostics(field, displacement, b)
        intervals = map(st._levels) do band
            (level = band.level, substeps = band.subdivisions, dt = st.dt / band.subdivisions)
        end
        diagnostic = (
            time = clock.time,
            step = clock.step,
            electric_energy = _ayh_dot(e, displacement) / 2,
            magnetic_energy = _amr_maxwell_magnetic_energy(field, b),
            last_dt = iszero(clock.step) ? zero(st.dt) : st.dt,
            electric = copy(field.electric),
            magnetic = copy(field.magnetic),
            level_intervals = intervals,
            finest_step = clock.finest_step,
            initial_energy = st.initial_energy,
            splitting_work = st.splitting_work,
            rounding_work = st.rounding_work,
            last_work = st._latest === nothing ? nothing : st._latest.work,
        )
        result = merge(diagnostic, gauss)
        if st._pending !== nothing
            completed = st._pending.completed
            result = merge(result, (pending = (; completed, remaining = st._substeps - completed),))
        end
        history = st._hierarchy_changes
        if history !== nothing
            result = merge(
                result,
                (
                    regrid_count = length(history.entries),
                    mesh_work = history.mesh_work,
                    last_regrid = deepcopy(last(history.entries)),
                ),
            )
        end
        if st._partition !== nothing
            result = merge(result, (partition = _amrp_diagnostics(st._partition),))
        end
        source = st._source
        source === nothing && return result
        last_current = if history !== nothing && iszero(field.step)
            history.source_opening.source.last_work
        else
            source.last_work
        end
        return merge(
            result,
            (
                charge = copy(source.charge),
                electric_gauss_defect = gauss.electric_gauss - source.charge[gauss.electric_nodes],
                last_current_work = last_current,
                total_current_work = source.total_work,
            ),
        )
    finally
        _amr_maxwell_release(st)
    end
end

include("adaptive_maxwell_multirate_regrid.jl")
include("adaptive_maxwell_pending.jl")
