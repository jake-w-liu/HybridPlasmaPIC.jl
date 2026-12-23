function _ayt_values(values::AbstractVector, count)
    Base.require_one_based_indexing(values)
    length(values) == count || throw(DimensionMismatch("adaptive Yee cochain length differs"))
    if values isa AbstractVector{_CompositeQ}
        all(isfinite, values) || throw(ArgumentError("adaptive Yee cochain must be finite"))
        return values
    end
    result = Vector{_CompositeQ}(undef, count)
    for i in eachindex(result)
        value = values[i]
        value isa Union{Integer,Rational,Float32,Float64} && isfinite(value) || throw(
            ArgumentError(
                "adaptive Yee cochain requires finite integers, rationals or IEEE floats",
            ),
        )
        result[i] = _exact_rational(value)
    end
    return result
end

_ayt_incidence_sum(row, values) =
    sum(entry -> entry.second * values[entry.first], row; init = zero(eltype(values)))

# The same sum for every row of `rows`, whose signs are integers. It runs over integers, so each
# row needs one greatest common divisor.
function _ayt_incidence_sums(rows, values)
    mpz = Base.GMP.MPZ
    integers, unit = _common_integers(values)
    total, product = BigInt(0), BigInt(0)
    return map(rows) do row
        mpz.set_si!(total, 0)
        for (id, sign) in row
            mpz.mul_si!(product, integers[id], sign)
            mpz.add!(total, product)
        end
        total // unit
    end
end

"""
    adaptive_yee_gradient(topology, node_values)

Return exact oriented potential differences on each edge. Values are extensive
cochains. A physical electrostatic line integral has the opposite sign.
"""
function adaptive_yee_gradient(topology::AdaptiveYeeTopology, node_values::AbstractVector)
    values = _ayt_values(node_values, length(topology.vertices))
    return [values[edge.vertices[2]] - values[edge.vertices[1]] for edge in topology.edges]
end

"""
    adaptive_yee_curl(topology, edge_integrals)

Return exact face circulations in the positive coordinate-axis normals. A
coarse/fine interface contributes one circulation per physical face tile.
"""
function adaptive_yee_curl(topology::AdaptiveYeeTopology, edge_integrals::AbstractVector)
    values = _ayt_values(edge_integrals, length(topology.edges))
    return _ayt_incidence_sums([face.edges for face in topology.faces], values)
end

"""
    adaptive_yee_divergence(topology, face_fluxes)

Return exact net outward flux per valid AMR leaf. Divide by a leaf's physical
volume in `topology.cell_volumes` to obtain a volume-averaged divergence.
"""
function adaptive_yee_divergence(topology::AdaptiveYeeTopology, face_fluxes::AbstractVector)
    values = _ayt_values(face_fluxes, length(topology.faces))
    return _ayt_incidence_sums(topology.cell_faces, values)
end

function _ayt_lattice_coordinate(x, n, length)
    position = x * n / length
    denominator(position) == 1 && 0 <= position <= n ||
        throw(ArgumentError("uniform Yee grid does not align with an adaptive entity"))
    return Int(numerator(position))
end

function _ayt_restrict_entity(components, entity, g, lengths, measure, electric)
    axis = entity.axis
    ranges = ntuple(3) do d
        first = _ayt_lattice_coordinate(entity.lower[d], g.n[d], lengths[d])
        if _yee_node(electric, axis, d)
            index = g.periodic[d] && first == g.n[d] ? 1 : first + 1
            return index:index
        end
        last = _ayt_lattice_coordinate(entity.upper[d], g.n[d], lengths[d])
        return (first+1):last
    end
    values = components[axis]
    total = sum(I -> _exact_rational(values[I]), CartesianIndices(ranges); init = zero(_CompositeQ))
    return measure[axis] * total
end

"""
    adaptive_yee_restrict(topology, g::YeeGrid{3}, fields::YeeFields{3})

Return `(; electric, magnetic)` as detached exact line integrals and face
fluxes. The uniform source grid must have the same domain and boundary mask
and exactly align with all adaptive entities. The integration measures use the
source Yee operator's represented spacings, preserving the discrete curl and
flux cancellations of the original data. Conducting walls require the ordinary
homogeneous Yee PEC values. The input field arrays are read-only.
"""
function adaptive_yee_restrict(
    topology::AdaptiveYeeTopology{T},
    g::YeeGrid{3,T},
    fields::YeeFields{3,T},
) where {T}
    isequal(topology.L, g.L) && topology.periodic_axes == g.periodic ||
        throw(ArgumentError("adaptive and uniform Yee domains or boundary masks differ"))
    finest_level = maximum(first, topology.addresses)
    for d = 1:3
        finer_cells = BigInt(topology.nbase[d]) << finest_level
        iszero(rem(g.n[d], finer_cells)) ||
            throw(ArgumentError("uniform Yee grid does not resolve the adaptive dyadic lattice"))
    end
    _yee_validate_fields(fields, g)
    _yee_validate_pec(fields, g)

    lengths = map(_exact_rational, g.L)
    dx = map(_exact_rational, g.dx)
    area = ntuple(d -> dx[mod1(d + 1, 3)] * dx[mod1(d + 2, 3)], 3)
    electric =
        [_ayt_restrict_entity(fields.E, edge, g, lengths, dx, true) for edge in topology.edges]
    magnetic =
        [_ayt_restrict_entity(fields.B, face, g, lengths, area, false) for face in topology.faces]
    return (; electric, magnetic)
end
