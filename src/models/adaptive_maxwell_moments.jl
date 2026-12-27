# On a refined parent A, project the magnetic fluxes onto constant H.
# Work in the direct sum of its descendant leaf forms. For each axis,
# R is the flux of a unit B, M is the leaf's geometric magnetic form
# divided by μ, U = sum(M μR) and G = sum((μR)' M (μR)) = sum(μV).
# One column of the projection energy is (U' b)^2 / G.
struct _AdaptiveMaxwellMoment
    faces::Vector{Pair{Int,_CompositeQ}}
    curl::Vector{Pair{Int,_CompositeQ}}
    weight::_CompositeQ

    function _AdaptiveMaxwellMoment(
        faces::Vector{Pair{Int,_CompositeQ}},
        curl::Vector{Pair{Int,_CompositeQ}},
        weight::_CompositeQ,
    )
        return new(faces, curl, weight)
    end
end

struct _AdaptiveMaxwellMoments
    added::Vector{_AdaptiveMaxwellMoment}
    removed::Vector{_AdaptiveMaxwellMoment}

    function _AdaptiveMaxwellMoments(
        added::Vector{_AdaptiveMaxwellMoment},
        removed::Vector{_AdaptiveMaxwellMoment},
    )
        return new(added, removed)
    end
end

function _amr_maxwell_moment_rows!(terms, field, magnetic::_AdaptiveYeeFormHodge, descendants)
    z = zero(_CompositeQ)
    weight = z
    rows = ntuple(_ -> Dict{Int,_CompositeQ}(), 3)
    for cell in descendants
        block = magnetic.blocks[cell]
        weight += magnetic.scales === nothing ? block.volume : block.volume / magnetic.scales[cell]
        for (f, row) in zip(block.entities, block.consistency), d = 1:3
            iszero(row[d]) && continue
            rows[d][f] = get(rows[d], f, z) + row[d]
        end
    end
    for row in rows
        faces = sort!([f => q for (f, q) in row if !iszero(q)]; by = first)
        load = Dict{Int,_CompositeQ}()
        for (f, q) in faces, (e, sign) in field.topology.faces[f].edges
            field._hodge.free_edges[e] || continue
            load[e] = get(load, e, z) + sign * q
        end
        curl = sort!([e => q for (e, q) in load if !iszero(q)]; by = first)
        isempty(curl) || push!(terms, _AdaptiveMaxwellMoment(faces, curl, weight))
    end
    return nothing
end

function _amr_maxwell_parent_moments(field, level)
    cells = Dict{NTuple{3,Int},Vector{Int}}()
    for (i, (depth, address)) in enumerate(field.topology.addresses)
        depth > level || continue
        parent = map(j -> ((j - 1) >> (depth - level)) + 1, address)
        push!(get!(Vector{Int}, cells, parent), i)
    end
    terms = _AdaptiveMaxwellMoment[]
    magnetic = field._hodge.magnetic
    for key in sort!(collect(keys(cells)))
        _amr_maxwell_moment_rows!(terms, field, magnetic, cells[key])
    end
    return terms
end

# Each band owns its leaf forms plus its refined parents' means, minus
# the means passed to the preceding band. The latter project onto a
# subspace of the former, so the band lies between zero and the full
# form. Bound the added positive rows of C' U U' C / G independently.
function _amr_maxwell_moment_bound(field, terms, leaf_bound, full_bound)
    isempty(terms) && return leaf_bound
    electric, factor = _ayh_cfl_electric(field._hodge.electric)
    rows = Dict{Int,_CompositeQ}()
    z = zero(_CompositeQ)
    for term in terms
        scale = sum(entry -> abs(last(entry)), term.curl; init = z) / term.weight
        for (e, q) in term.curl
            rows[e] = get(rows, e, z) + abs(q) * scale
        end
    end
    bound = maximum((value / electric[e] for (e, value) in rows); init = z)
    return min(full_bound, leaf_bound + field._speed_squared * factor * bound)
end

function _amr_maxwell_moment_kick!(displacement, b, terms, coefficient)
    for term in terms
        mean = zero(_CompositeQ)
        for (f, q) in term.faces
            mean += b[f] * q
        end
        iszero(mean) && continue
        impulse = coefficient * mean / term.weight
        for (e, q) in term.curl
            displacement[e] += impulse * q
        end
    end
    return nothing
end
