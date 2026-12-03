"""
    AdaptiveYeeHallInduction(mesh::CartesianAMRHierarchy{3})

Prepare the exact Whitney edge and Raviart–Thomas face mass forms on a
fixed adaptive Yee fan. The Hall spatial operator uses normalized unit
magnetic permeability and the topology's homogeneous PEC and periodic masks.
Pass positive prescribed ion charge density to `adaptive_yee_hall_induction`.
"""
struct AdaptiveYeeHallInduction{T<:Union{Float32,Float64}}
    topology::AdaptiveYeeTopology{T}
    _hodge::_AdaptiveYeeHodge{_AdaptiveYeeFanForm}
    _tetrahedra::Vector{Vector{_AycTetrahedron}}

    function AdaptiveYeeHallInduction(mesh::CartesianAMRHierarchy{3,T}) where {T}
        coupling = AdaptiveYeeCoupling(mesh)
        topology = coupling.topology
        tetrahedra = coupling.tetrahedra
        geometry = _amv_hodge(topology, nothing, nothing)
        electric = _ayh_fan_form(geometry.electric, tetrahedra, nothing, Val(:electric))
        magnetic = _ayh_fan_form(geometry.magnetic, tetrahedra, nothing, Val(:magnetic))
        hodge = _AdaptiveYeeHodge(
            electric,
            magnetic,
            geometry.free_edges,
            geometry.free_faces,
            geometry.free_vertices,
        )
        return new{T}(topology, hodge, tetrahedra)
    end
end

# Normalized degree-three tetrahedral weights. The outer product of an affine
# test field, the affine Whitney current and the affine RT field is cubic.
const _AYHI_CUBATURE = (
    ((1//4, 1//4, 1//4, 1//4), -4//5),
    ((1//2, 1//6, 1//6, 1//6), 9//20),
    ((1//6, 1//2, 1//6, 1//6), 9//20),
    ((1//6, 1//6, 1//2, 1//6), 9//20),
    ((1//6, 1//6, 1//6, 1//2), 9//20),
)

function _ayhi_edge_solve(
    operator::AdaptiveYeeHallInduction,
    load::Vector{_CompositeQ},
    quantity,
)
    hodge = operator._hodge
    free = hodge.free_edges
    values = _ayh_inverse(hodge.electric, free, load)
    represented = _ayh_apply(hodge.electric, values)
    for i in eachindex(load)
        valid = free[i] ? represented[i] == load[i] : iszero(values[i]) && iszero(load[i])
        valid || throw(ArgumentError("adaptive Hall $(quantity) violates its free edge equation"))
    end
    return values
end

function _ayhi_tetra_load!(
    local_load::Vector{_CompositeQ},
    tet::_AycTetrahedron,
    edge_current::NTuple{6,_CompositeQ},
    magnetic::AbstractVector{_CompositeQ},
    inverse_density::_CompositeQ,
)
    gradients = _ayc_gradients(tet)
    local_flux = map(row -> _ayt_incidence_sum(row, magnetic), tet.magnetic)
    volume_over_density = tet.volume * inverse_density
    fill!(local_load, zero(_CompositeQ))
    for (barycentric, weight) in _AYHI_CUBATURE
        basis = map(_AYC_TETRA_EDGES) do edge
            i, j = edge
            return ntuple(Val(3)) do d
                barycentric[i] * gradients[j][d] - barycentric[j] * gradients[i][d]
            end
        end
        # Use the identical basis for the reconstructed current and the
        # transpose load. This makes their work cancel at each sample.
        current = ntuple(Val(3)) do d
            return sum(i -> edge_current[i] * basis[i][d], 1:6)
        end
        point = ntuple(Val(3)) do d
            return sum(a -> barycentric[a] * tet.points[a][d], 1:4)
        end
        hall = _ayc_cross(current, _ayc_magnetic_from_local_flux(tet, point, local_flux))
        scale = weight * volume_over_density
        for i in eachindex(local_load)
            local_load[i] += scale * _ayc_dot(basis[i], hall)
        end
    end
    return nothing
end

function _ayhi_load(operator, current, magnetic, inverse_density)
    free = operator._hodge.free_edges
    load = fill(zero(_CompositeQ), length(free))
    all(iszero, current) && return load
    local_load = fill(zero(_CompositeQ), length(_AYC_TETRA_EDGES))
    for (fan, coefficient) in zip(operator._tetrahedra, inverse_density), tet in fan
        edge_current = map(row -> _ayt_incidence_sum(row, current), tet.edges)
        all(iszero, edge_current) && continue
        _ayhi_tetra_load!(local_load, tet, edge_current, magnetic, coefficient)
        for (row, sample) in zip(tet.edges, local_load), (edge, weight) in row
            free[edge] && (load[edge] += sample * weight)
        end
    end
    return load
end

"""
    adaptive_yee_hall_induction(operator, magnetic, ion_charge_density)

Return exact edge current and Hall electric cochains, their dual loads, the
face magnetic tendency, and the corresponding work and divergence rates.
`magnetic` supplies oriented face fluxes at the evaluation state. Ion charge
density is a finite strictly positive scalar or an intensive leaf vector in
canonical address order. Evaluation leaves both inputs untouched.
"""
function adaptive_yee_hall_induction(
    operator::AdaptiveYeeHallInduction,
    magnetic::AbstractVector,
    ion_charge_density,
)
    topology = operator.topology
    hodge = operator._hodge
    b = _ayt_values(magnetic, length(topology.faces))
    all(i -> hodge.free_faces[i] || iszero(b[i]), eachindex(b)) ||
        throw(ArgumentError("adaptive Hall PEC requires zero normal magnetic flux"))
    density = _amv_leaf_values(ion_charge_density, length(topology.addresses), "ion charge density")
    all(>(zero(_CompositeQ)), density) ||
        throw(ArgumentError("adaptive Hall requires strictly positive ion charge density"))

    magnetic_dual = _ayh_apply(hodge.magnetic, b)
    current_load = _amv_adjoint_curl_rows(operator, magnetic_dual)
    current = _ayhi_edge_solve(operator, current_load, "Ampère current")
    hall_load = _ayhi_load(operator, current, b, map(inv, density))
    electric = _ayhi_edge_solve(operator, hall_load, "electric Hall load")
    magnetic_rate = map(-, adaptive_yee_curl(topology, electric))
    divergence_rate = adaptive_yee_divergence(topology, magnetic_rate)
    all(iszero, divergence_rate) &&
        all(i -> hodge.free_faces[i] || iszero(magnetic_rate[i]), eachindex(magnetic_rate)) ||
        throw(ArgumentError("adaptive Hall tendency violates magnetic divergence or PEC"))

    hall_work = _ayh_dot(current, hall_load)
    magnetic_energy_rate = _ayh_dot(magnetic_dual, magnetic_rate)
    iszero(hall_work) &&
        _ayh_dot(current_load, electric) == hall_work &&
        magnetic_energy_rate == -hall_work ||
        throw(ArgumentError("adaptive Hall violated the exact Hall work pairing"))
    return (;
        current,
        current_load,
        electric,
        hall_load,
        magnetic_rate,
        divergence_rate,
        hall_work,
        magnetic_energy_rate,
    )
end
