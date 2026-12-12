const _CAM_CONTEXT = "CUDA adaptive multirate Maxwell"
const _CAMQ = _CH._CompositeQ

struct _CAMMatrix
    ptr::_CHT
    col::_CHT
    value::_CHF
end

struct _CAMKick
    hodge::_CAMMatrix
    faces::_CHT
    adjoint::_CAMMatrix
    edges::_CHT
end

struct _CAMAction
    # Zero denotes Faraday drift; positive entries refer to magnetic levels.
    band::Int
    factor::Float64
end

struct _CAMPlan
    field::_CH.AdaptiveMaxwellVacuum{Float64}
    electric::_CAMMatrix
    magnetic::_CAMMatrix
    curl::_CAMMatrix
    charge::_CAMMatrix
    divergence::_CAMMatrix
    bands::Vector{_CAMKick}
    actions::Vector{_CAMAction}
    diagonal_inverse::_CHF
    free_edges::_CHT
    free_faces::_CHT
    free_vertices::_CHT
    diagonal::Bool
    magnetic_energy_factor::Float64
    fast_dt::Float64
    substeps::Int
    depth::Tuple
    charge_width::Int
    divergence_width::Int
end

_cam_exact_rows(n) = [Dict{Int,_CAMQ}() for _ = 1:n]

function _cam_coefficient(x)
    y = _CH._from_exact(Float64, x)
    _ch_supported(y) && (iszero(x) || !iszero(y)) ||
        throw(ArgumentError("$_CAM_CONTEXT coefficient exceeds the represented normal range"))
    return y
end

function _cam_csr(rows)
    ptr = UInt32[1]
    col = UInt32[]
    value = Float64[]
    length(rows) < _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CAM_CONTEXT row count exceeds the device index range"))
    for row in rows
        for j in sort!(collect(keys(row)))
            iszero(row[j]) && continue
            1 <= j <= _CH_INDEX_LIMIT ||
                throw(ArgumentError("$_CAM_CONTEXT column exceeds the device index range"))
            push!(col, UInt32(j))
            push!(value, _cam_coefficient(row[j]))
        end
        length(col) < _CH_INDEX_LIMIT ||
            throw(ArgumentError("$_CAM_CONTEXT matrix exceeds the device index range"))
        push!(ptr, UInt32(length(col) + 1))
    end
    return _CAMMatrix(_ch_device_vector(ptr), _ch_device_vector(col), _ch_device_vector(value))
end

function _cam_hodge_entry(form::_CH._AdaptiveYeeFanForm, leaf, a, b)
    return form.blocks[leaf].matrix[a, b]
end

function _cam_hodge_entry(form::_CH._AdaptiveYeeFormHodge, leaf, a, b)
    block = form.blocks[leaf]
    d = a == b ? block.weights[a] : zero(_CAMQ)
    if !block.lumped
        i, j = block.entities[a], block.entities[b]
        qa, qb = block.consistency[a], block.consistency[b]
        cross = _CH._ayh_dot(qa, qb)
        # Expand Q Qᵀ/V + (I − R Qᵀ/V)ᵀ D (I − R Qᵀ/V).
        # On each leaf Rᵀ D R = V I.
        ri = block.weights[a] * form.measures[i]
        rj = block.weights[b] * form.measures[j]
        d += (2cross - ri * qb[form.directions[i]] - rj * qa[form.directions[j]]) / block.volume
    end
    return _CH._ayh_scale(d, form.scales === nothing ? nothing : form.scales[leaf])
end

function _cam_leaf_entries(f, form, leaves)
    for leaf in leaves
        block = form.blocks[leaf]
        for (ia, a) in enumerate(block.entities)
            columns =
                block isa _CH._AdaptiveYeeHodgeBlock && block.lumped ? (ia:ia) :
                eachindex(block.entities)
            for ib in columns
                x = _cam_hodge_entry(form, leaf, ia, ib)
                iszero(x) || f(a, block.entities[ib], x)
            end
        end
    end
    return nothing
end

function _cam_form(form)
    rows = _cam_exact_rows(length(form.diagonal))
    _cam_leaf_entries(form, eachindex(form.blocks)) do i, j, coefficient
        rows[i][j] = get(rows[i], j, zero(_CAMQ)) + coefficient
    end
    return rows
end

function _cam_row_rounding(row)
    return sum(values(row); init = zero(_CAMQ)) do v
        abs(_CH._exact_rational(_cam_coefficient(v)) - v)
    end
end

function _cam_kick_rows(topology, magnetic, band, free, upper, factor)
    rows = Dict(i => Dict{Int,_CAMQ}() for i in band.faces)
    _cam_leaf_entries(magnetic, band.leaves) do i, j, coefficient
        row = rows[i]
        row[j] = get(row, j, zero(_CAMQ)) + coefficient
    end
    adjoint = Dict{Int,Dict{Int,_CAMQ}}()
    for i in band.faces, (edge, sign) in topology.faces[i].edges
        if free[edge]
            row = get!(() -> Dict{Int,_CAMQ}(), adjoint, edge)
            row[i] = get(row, i, zero(_CAMQ)) + sign
        end
    end
    support = sort!([i for (i, row) in adjoint if any(!iszero, values(row))])
    error = maximum(i -> _cam_row_rounding(rows[i]) / (factor * upper[i]), band.faces)
    kick = _CAMKick(
        _cam_csr([rows[i] for i in band.faces]),
        _ch_device_vector(UInt32.(band.faces)),
        _cam_csr([adjoint[i] for i in support]),
        _ch_device_vector(UInt32.(support)),
    )
    return kick, error
end

function _cam_oriented_rows(boundaries)
    rows = _cam_exact_rows(length(boundaries))
    for (row, terms) in zip(rows, boundaries), (i, sign) in terms
        row[i] = get(row, i, zero(_CAMQ)) + sign
    end
    return rows
end

function _cam_timeline!(actions, levels, band, h, repeats, c2)
    half_kick = _cam_coefficient(h * c2 / 2)
    full_kick = repeats > 1 ? _cam_coefficient(h * c2) : half_kick
    push!(actions, _CAMAction(band, half_kick))
    for interval = 1:repeats
        if band == length(levels)
            push!(actions, _CAMAction(0, _cam_coefficient(h)))
        else
            faster = levels[band+1].subdivisions ÷ levels[band].subdivisions
            _cam_timeline!(actions, levels, band + 1, h / faster, faster, c2)
        end
        push!(actions, _CAMAction(band, interval == repeats ? half_kick : full_kick))
    end
    return nothing
end

function _cam_make_plan(field, dt, limit)
    topology, hodge = field.topology, field._hodge
    levels, _, fast, substeps = _CH._amr_maxwell_schedule(field, dt, limit)
    _ch_positive("adaptive Maxwell finest interval", fast)
    e = _cam_form(hodge.electric)
    free = hodge.free_edges
    m = _cam_form(hodge.magnetic)
    lower, electric_factor = _CH._ayh_cfl_electric(hodge.electric)
    upper, magnetic_factor = _CH._ayh_cfl_magnetic(hodge.magnetic)
    e_error = maximum(i -> electric_factor * _cam_row_rounding(e[i]) / lower[i], eachindex(e))
    e_error < 1 ||
        throw(ArgumentError("$_CAM_CONTEXT coefficient rounding loses the positive Hodge bound"))
    # The comparison diagonals bound the symmetric coefficient perturbations
    # by their absolute row sums. Include rounded kick factors in the existing
    # finest-CFL and per-band stability admission.
    edrift = (1 + _CH._exact_rational(eps(Float64))) / (1 - e_error)
    duration = _CH._exact_rational(dt)
    bands = _CAMKick[]
    m_error = zero(_CAMQ)
    for band in levels
        kick, b_error = _cam_kick_rows(topology, hodge.magnetic, band, free, upper, magnetic_factor)
        duration^2 * band.frequency_bound * edrift * (1 + b_error) < 4 * big(band.subdivisions)^2 ||
            throw(ArgumentError("$_CAM_CONTEXT represented level kick exceeds its bound"))
        m_error += b_error
        push!(bands, kick)
    end
    frequency = _CH._amv_frequency_bound(topology, hodge, field._speed_squared)
    _CH._exact_rational(fast)^2 * frequency * edrift * (1 + m_error) < 4 ||
        throw(ArgumentError("$_CAM_CONTEXT represented finest interval exceeds its CFL bound"))
    diagonal = all(eachindex(e)) do i
        !free[i] || all(j -> j == i || !free[j] || iszero(e[i][j]), keys(e[i]))
    end
    diagonal_inverse = [
        free[i] ?
        _ch_positive("adaptive Maxwell Jacobi inverse", inv(_cam_coefficient(e[i][i]))) : 0.0
        for i in eachindex(e)
    ]
    oriented_charge = [Pair{Int,Int}[] for _ in topology.vertices]
    for (i, edge) in enumerate(topology.edges)
        tail, head = edge.vertices
        push!(oriented_charge[tail], i => 1)
        push!(oriented_charge[head], i => -1)
    end
    charge = _cam_oriented_rows(oriented_charge)
    divergence = _cam_oriented_rows(topology.cell_faces)
    actions = _CAMAction[]
    _cam_timeline!(actions, levels, 1, duration, 1, field._speed_squared)
    count(a -> a.band == 0, actions) == substeps ||
        throw(ArgumentError("$_CAM_CONTEXT device schedule differs from the host finest cadence"))
    return _CAMPlan(
        field,
        _cam_csr(e),
        _cam_csr(m),
        _cam_csr(_cam_oriented_rows(getproperty.(topology.faces, :edges))),
        _cam_csr(charge),
        _cam_csr(divergence),
        bands,
        actions,
        _ch_device_vector(diagonal_inverse),
        _ch_device_vector(UInt32.(free)),
        _ch_device_vector(UInt32.(hodge.free_faces)),
        _ch_device_vector(UInt32.(hodge.free_vertices)),
        diagonal,
        _cam_coefficient(field._speed_squared / 2),
        fast,
        substeps,
        _CH._amr_maxwell_level_layout(levels),
        maximum(length, charge),
        maximum(length, divergence),
    )
end
