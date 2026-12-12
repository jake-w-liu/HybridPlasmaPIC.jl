function _open_hall_multidim_tensor_faces(op::MixedShockOperators{D}, graph) where {D}
    dx = map(_exact_rational, op.dx)
    full_volume = prod(dx)
    faces = map(graph.faces) do face
        i, j, d, area = face
        return (i, j, d, 0, 0, area * dx[d])
    end
    sites = LinearIndices(op.n)
    for d = 1:D, e = (d+1):D
        (isone(op.n[d]) || isone(op.n[e])) && continue
        for orientation in (-1, 1), I in CartesianIndices(op.n)
            i, j = I[d], I[e]
            d == 1 && i == op.n[d] && continue
            across = i == op.n[d] ? 1 : i + 1
            shift = j + orientation
            along = shift < 1 ? op.n[e] : shift > op.n[e] ? 1 : shift
            index = Base.setindex(Base.setindex(Tuple(I), across, d), along, e)
            J = CartesianIndex(index)
            # x-crossing links use the full SBP cell measure. Links staying
            # in one x plane use its (possibly half-weight) dual volume.
            measure = d == 1 ? full_volume : graph.volume[I]
            push!(faces, (sites[I], sites[J], d, e, orientation, measure))
        end
    end
    return faces
end

struct _OpenHallTensorDiffusionGeometry{G}
    data::G
end

function _open_hall_multidim_tensor_geometry(st, work, graph, density)
    Q = _exact_rational
    gamma = Q(st.model.closure.γ) - 1
    inverse_density = map(n -> inv(Q(n)), density)
    inverse_capacity = map((v, inv_n) -> gamma * inv_n / v, graph.volume, inverse_density)
    data = (
        coefficients = _open_hall_aligned_coefficients(work.coefficient),
        inverse_spacing = map(d -> inv(Q(d)), st.op.dx),
        resolved = map(>(1), st.op.n),
        inverse_density = inverse_density,
        inverse_capacity = inverse_capacity,
        volume = graph.volume,
        faces = work.faces,
    )
    return _OpenHallTensorDiffusionGeometry(data)
end

function _open_hall_tensor_node(::Type{T}, pressure, B, i, data, ::Val{D}) where {T,D}
    z = zero(_OpenHallQ)
    if iszero(pressure)
        axial = ntuple(_ -> z, Val(D))
        return (; axial, cross = ntuple(_ -> axial, Val(D)))
    end
    temperature = _exact_rational(pressure) * data.inverse_density[i]
    tensor = _open_hall_aligned_tensor(T, temperature, B, i, data.coefficients)
    beta = ntuple(d -> tensor.field[d] * data.inverse_spacing[d], Val(D))
    strength = tensor.theta_scale * tensor.tensor_factor
    cross = ntuple(Val(D)) do d
        ntuple(Val(D)) do e
            return d == e || !data.resolved[d] || !data.resolved[e] ? z :
                   strength * beta[d] * beta[e]
        end
    end
    axial = ntuple(Val(D)) do d
        data.resolved[d] || return z
        diagonal = tensor.theta_scale * tensor.isotropic * data.inverse_spacing[d]^2 +
                   strength * beta[d]^2
        value = diagonal - sum(abs, cross[d])
        value >= 0 || throw(_OpenHallRetry(:donor_tensor_row, (axis = d, index = i)))
        return value
    end
    return (; axial, cross)
end

_open_hall_multidim_stage_diffusion(diffusion, pressure, B) = diffusion

function _open_hall_multidim_stage_diffusion(
    diffusion::_OpenHallTensorDiffusionGeometry, pressure::Array{T,D}, B,
) where {T,D}
    data = diffusion.data
    nodal = map(eachindex(pressure)) do i
        return _open_hall_tensor_node(T, pressure[i], B, i, data, Val(D))
    end
    z = zero(_OpenHallQ)
    total_conductance = fill(z, size(pressure))
    conductance = map(data.faces) do face
        i, j, d, e, direction, measure = face
        left, right = nodal[i], nodal[j]
        strength = if iszero(e)
            left.axial[d] + right.axial[d]
        else
            max(z, direction * left.cross[d][e]) + max(z, direction * right.cross[d][e])
        end
        iszero(strength) && return z
        value = measure * strength / 2
        total_conductance[i] += value
        total_conductance[j] += value
        return value
    end
    return (
        faces = data.faces,
        conductance = conductance,
        inverse_capacity = data.inverse_capacity,
        row_loss = map(*, total_conductance, data.inverse_capacity, data.volume),
        saturation = nothing,
    )
end
