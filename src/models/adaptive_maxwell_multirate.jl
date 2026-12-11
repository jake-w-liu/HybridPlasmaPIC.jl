struct _AdaptiveMaxwellLevel
    level::Int
    subdivisions::Int
    leaves::Vector{Int}
    faces::Vector{Int}
    frequency_bound::_CompositeQ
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

"""
    AdaptiveMaxwellMultirate(topology; dt, c=1, permittivity=nothing,
                             permeability=nothing, max_substeps=1024)

Source-free adaptive Maxwell with synchronized fields at a fixed macro interval
`dt`. Each refinement level owns its local magnetic Hodge contributions and
uses a dyadic kick interval. A common constitutive solve supplies Faraday drift
on the finest clock. A symmetric split advances the original spatial Maxwell
operator and retains the bulk electric and magnetic Gauss quantities in exact
candidate arithmetic. Use `init!`, `step_maxwell!` and
`adaptive_maxwell_diagnostics` for the completed macro state.
"""
mutable struct AdaptiveMaxwellMultirate{T<:Union{Float32,Float64}}
    const _field::AdaptiveMaxwellVacuum{T}
    const _levels::Vector{_AdaptiveMaxwellLevel}
    const dt::T
    const _fast_dt::T
    const _substeps::Int
    initial_energy::_CompositeQ
    splitting_work::_CompositeQ
    rounding_work::_CompositeQ
    _latest::Union{Nothing,_AdaptiveMaxwellMultirateStep{T}}
end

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

function _amr_maxwell_levels(field, maximum_substeps)
    leaves = Dict{Int,Vector{Int}}()
    for (i, (level, _)) in enumerate(field.topology.addresses)
        push!(get!(() -> Int[], leaves, level), i)
    end
    levels = sort!(collect(keys(leaves)))
    largest = big(1) << (last(levels) - first(levels))
    largest <= maximum_substeps ||
        throw(ArgumentError("adaptive Maxwell multirate schedule exceeds max_substeps"))
    magnetic = field._hodge.magnetic
    return map(levels) do level
        cells = leaves[level]
        support = Set{Int}()
        for leaf in cells
            union!(support, magnetic.blocks[leaf].entities)
        end
        faces = sort!(collect(support))
        subdivisions = 1 << (level - first(levels))
        bound = _amr_maxwell_frequency_bound(field, faces)
        _AdaptiveMaxwellLevel(level, subdivisions, cells, faces, bound)
    end
end

function AdaptiveMaxwellMultirate(
    topology::AdaptiveYeeTopology{T};
    dt::Real,
    c = 1,
    permittivity = nothing,
    permeability = nothing,
    max_substeps = 1024,
) where {T}
    limit = _require_positive_intlike("adaptive Maxwell max_substeps", max_substeps)
    field = AdaptiveMaxwellVacuum(topology; c, permittivity, permeability)
    levels = _amr_maxwell_levels(field, limit)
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
    z = zero(_CompositeQ)
    return AdaptiveMaxwellMultirate(field, levels, h, fast, substeps, z, z, z, nothing)
end

function _amr_maxwell_kick!(field, displacement, b, band, scratch, h)
    magnetic = field._hodge.magnetic
    dual, average, correction = scratch
    z = zero(_CompositeQ)
    for f in band.faces
        dual[f] = z
    end
    for leaf in band.leaves
        _ayh_add_leaf!(dual, magnetic, b, leaf, magnetic.scales, average, correction)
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

function _amr_maxwell_drift!(field, displacement, b, h)
    electric = _ayh_inverse(field._hodge.electric, field._hodge.free_edges, displacement)
    for (i, face) in enumerate(field.topology.faces)
        b[i] -= h * _ayt_incidence_sum(face.edges, electric)
    end
    return nothing
end

function _amr_maxwell_split!(field, levels, level, displacement, b, scratch, h, repeats)
    band = levels[level]
    half = h / 2
    _amr_maxwell_kick!(field, displacement, b, band, scratch, half)
    for interval = 1:repeats
        if level == length(levels)
            _amr_maxwell_drift!(field, displacement, b, h)
        else
            faster = levels[level+1].subdivisions ÷ band.subdivisions
            _amr_maxwell_split!(
                field, levels, level + 1, displacement, b, scratch, h / faster, faster,
            )
        end
        # Adjacent half kicks share the same magnetic cochain and combine exactly.
        _amr_maxwell_kick!(field, displacement, b, band, scratch, interval == repeats ? half : h)
    end
    return nothing
end

_amr_maxwell_magnetic_energy(field, b) =
    field._speed_squared * _amv_square_sum(field._hodge.magnetic, b) / 2

function _amr_maxwell_energy(field, e, b)
    electric = _amv_square_sum(field._hodge.electric, e) / 2
    return electric + _amr_maxwell_magnetic_energy(field, b)
end

function _amr_maxwell_candidate(st::AdaptiveMaxwellMultirate{T}, e, b) where {T}
    field, topology = st._field, st._field.topology
    hodge = field._hodge
    opening_displacement = _ayh_apply(hodge.electric, e)
    displacement, flux = copy(opening_displacement), copy(b)
    z = zero(_CompositeQ)
    scratch = (fill(z, length(b)), fill(z, 3), fill(z, 3))
    duration = _exact_rational(st.dt)
    _amr_maxwell_split!(field, st._levels, 1, displacement, flux, scratch, duration, 1)
    field_e = _ayh_inverse(hodge.electric, hodge.free_edges, displacement)
    _amv_pec(hodge, field_e, flux)
    closing_displacement = _ayh_apply(hodge.electric, field_e)
    charge = _amv_nodal_divergence(topology, closing_displacement - opening_displacement)
    all(i -> !hodge.free_vertices[i] || iszero(charge[i]), eachindex(charge)) &&
        all(iszero, adaptive_yee_divergence(topology, flux - b)) ||
        throw(ArgumentError("adaptive multirate Maxwell split changed a Gauss constraint"))

    electric, magnetic = _amv_materialize(T, field_e), _amv_materialize(T, flux)
    stored_e, stored_b = _amv_fields(field, electric, magnetic)
    initial = _ayh_dot(e, opening_displacement) / 2 + _amr_maxwell_magnetic_energy(field, b)
    exact_electric = _ayh_dot(field_e, closing_displacement) / 2
    exact_final = exact_electric + _amr_maxwell_magnetic_energy(field, flux)
    stored_final = _amr_maxwell_energy(field, stored_e, stored_b)
    work = _AdaptiveMaxwellMultirateWork((
        initial, exact_final, stored_final, exact_final - initial, stored_final - exact_final,
    ))
    return (; electric, magnetic, work)
end

function _amr_maxwell_clock(st)
    field = st._field
    _amv_storage(field)
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    count, remainder = divrem(field.step, st._substeps)
    completed = iszero(count) ? st._latest === nothing :
                st._latest !== nothing && isequal(field.last_dt, st._fast_dt)
    iszero(remainder) && completed ||
        throw(ArgumentError("adaptive Maxwell clock is outside a completed macro boundary"))
    return count
end

function init!(
    st::AdaptiveMaxwellMultirate{T},
    electric::AbstractVector,
    magnetic::AbstractVector,
) where {T}
    field = st._field
    _amv_acquire(field)
    try
        _amv_storage(field)
        e, b = _amv_fields(field, electric, magnetic)
        stored_e, stored_b = _amv_materialize(T, e), _amv_materialize(T, b)
        z = zero(_CompositeQ)
        initial = _amr_maxwell_energy(field, _amv_fields(field, stored_e, stored_b)...)
        _amv_publish!(field, stored_e, stored_b, zero(T), 0, zero(T), z)
        st.initial_energy, st.splitting_work, st.rounding_work, st._latest = initial, z, z, nothing
        return st
    finally
        _amv_release(field)
    end
end

function step_maxwell!(st::AdaptiveMaxwellMultirate{T}, dt::Real = st.dt) where {T}
    field = st._field
    _amv_acquire(field)
    try
        _amr_maxwell_clock(st)
        duration = _amv_duration(field, dt)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        iszero(duration) && return st
        isequal(duration, st.dt) ||
            throw(ArgumentError("adaptive Maxwell multirate requires its fixed macro duration"))
        next = Base.checked_add(field.step, st._substeps)
        time = _fixed_step_replayed_time(st._fast_dt, st._substeps, field.time)
        candidate = _amr_maxwell_candidate(st, e, b)
        work = candidate.work
        work.initial == st.initial_energy + st.splitting_work + st.rounding_work ||
            throw(ArgumentError("adaptive Maxwell multirate opening energy changed; call init!"))
        latest = _AdaptiveMaxwellMultirateStep(copy(field.electric), copy(field.magnetic), work)
        splitting, rounding = st.splitting_work + work.splitting, st.rounding_work + work.rounding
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
        return st
    finally
        _amv_release(field)
    end
end

step!(st::AdaptiveMaxwellMultirate, dt::Real = st.dt) = step_maxwell!(st, dt)

"""Return detached synchronized fields, Gauss quantities and physical-energy changes."""
function adaptive_maxwell_diagnostics(st::AdaptiveMaxwellMultirate)
    field = st._field
    _amv_acquire(field)
    try
        count = _amr_maxwell_clock(st)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        displacement = _ayh_apply(field._hodge.electric, e)
        gauss = _amv_gauss_diagnostics(field, displacement, b)
        intervals = map(st._levels) do band
            (level = band.level, substeps = band.subdivisions, dt = st.dt / band.subdivisions)
        end
        diagnostic = (
            time = field.time,
            step = count,
            electric_energy = _ayh_dot(e, displacement) / 2,
            magnetic_energy = _amr_maxwell_magnetic_energy(field, b),
            last_dt = iszero(count) ? zero(st.dt) : st.dt,
            electric = copy(field.electric),
            magnetic = copy(field.magnetic),
            level_intervals = intervals,
            finest_step = field.step,
            initial_energy = st.initial_energy,
            splitting_work = st.splitting_work,
            rounding_work = st.rounding_work,
            last_work = st._latest === nothing ? nothing : st._latest.work,
        )
        return merge(diagnostic, gauss)
    finally
        _amv_release(field)
    end
end
