"Receipt of a cold composite Q1 solve, independently checked in original charge units."
struct AdaptiveCompositeESSolveReport{T<:Union{Float32,Float64}}
    iterations::Int
    status::String
    solved::Bool
    max_residual::_CompositeQ
    source_norm::_CompositeQ
    tolerance::_CompositeQ
    scale::_CompositeQ
end
const _AcqNeumannFaceFlux = Union{_CompositeQ,NTuple{2,_CompositeQ},NTuple{4,_CompositeQ}}
const _AcqPermittivityTensor{D} = NTuple{D,NTuple{D,_CompositeQ}}
# Canonical composite meshes have two or three axes. Restrict tensor
# dispatch to those shapes so it cannot intersect the diagonal tuple at D=0.
const _AcqFullPermittivity = Union{_AcqPermittivityTensor{2},_AcqPermittivityTensor{3}}
const _AcqMaterialRegions{D} = Union{
    Dict{Tuple{Int,NTuple{D,Int}},_CompositeQ},
    Dict{Tuple{Int,NTuple{D,Int}},NTuple{D,_CompositeQ}},
    Dict{Tuple{Int,NTuple{D,Int}},_AcqPermittivityTensor{D}},
}
const _AcqMaterialCoefficients = Union{
    Nothing,
    Vector{_CompositeQ},
    Vector{NTuple{2,_CompositeQ}},
    Vector{NTuple{3,_CompositeQ}},
    Vector{_AcqPermittivityTensor{2}},
    Vector{_AcqPermittivityTensor{3}},
}

struct _AdaptiveQ1Electrode
    master::Vector{_CompositeQ}
    raw::Vector{_CompositeQ}
    reaction::Vector{_CompositeQ}
    field_energy::_CompositeQ
end
struct _AdaptiveQ1Data{M,C<:_AcqMaterialCoefficients}
    mesh::M
    stencils::Vector{Matrix{_CompositeQ}}
    stencil_index::Vector{Int}
    diagonal::Vector{_CompositeQ}
    scale::_CompositeQ
    electrode::Union{Nothing,_AdaptiveQ1Electrode}
    permittivity::C
    neumann_load::Union{Nothing,Vector{_CompositeQ}}

    function _AdaptiveQ1Data{M,C}(
        mesh::M,
        stencils::Vector{Matrix{_CompositeQ}},
        stencil_index::Vector{Int},
        diagonal::Vector{_CompositeQ},
        scale::_CompositeQ,
        electrode::Union{Nothing,_AdaptiveQ1Electrode},
        permittivity::C,
        neumann_load::Union{Nothing,Vector{_CompositeQ}},
    ) where {M,C<:_AcqMaterialCoefficients}
        return new{M,C}(
            mesh,
            stencils,
            stencil_index,
            diagonal,
            scale,
            electrode,
            permittivity,
            neumann_load,
        )
    end
end
function _AdaptiveQ1Data(
    mesh::M,
    stencils::Vector{Matrix{_CompositeQ}},
    stencil_index::Vector{Int},
    diagonal::Vector{_CompositeQ},
    scale::_CompositeQ,
    electrode::Union{Nothing,_AdaptiveQ1Electrode},
    permittivity::C,
    neumann_load::Union{Nothing,Vector{_CompositeQ}},
) where {M,C<:_AcqMaterialCoefficients}
    return _AdaptiveQ1Data{M,C}(
        mesh,
        stencils,
        stencil_index,
        diagonal,
        scale,
        electrode,
        permittivity,
        neumann_load,
    )
end
_acq_max(a) = maximum(abs, a; init = zero(_CompositeQ))

function _acq_relative_permittivity(value)
    value isa Union{Integer,Rational,Float32,Float64} && isfinite(value) && value > 0 ||
        throw(ArgumentError("composite relative permittivity must be finite and positive"))
    return deepcopy(_exact_rational(value))
end

_acq_canonical_diagonal(diagonal) = all(==(first(diagonal)), diagonal) ? first(diagonal) : diagonal

function _acq_tensor_component(value)
    value isa Union{Integer,Rational,Float32,Float64} && isfinite(value) ||
        throw(ArgumentError("composite permittivity tensor entries must be finite real values"))
    return deepcopy(_exact_rational(value))
end

function _acq_tensor_determinant(tensor::_AcqPermittivityTensor{3})
    a, b, c = tensor[1]
    _, d, e = tensor[2]
    f = tensor[3][3]
    return a * (d * f - e^2) - b * (b * f - c * e) + c * (b * e - c * d)
end

_acq_tensor_axes(::Val{2}) = ((1, 1), (1, 2), (2, 2))
_acq_tensor_axes(::Val{3}) = (_acq_tensor_axes(Val(2))..., (1, 3), (2, 3), (3, 3))

function _acq_canonical_tensor(tensor::_AcqPermittivityTensor{D}) where {D}
    has_cross_terms = false
    for e = 2:D, d = 1:(e-1)
        tensor[d][e] == tensor[e][d] ||
            throw(ArgumentError("composite permittivity tensor must be symmetric"))
        has_cross_terms |= !iszero(tensor[d][e])
    end
    # Sylvester's criterion on the original exact entries.
    leading_minor = tensor[1][1] * tensor[2][2] - tensor[1][2]^2
    tensor[1][1] > 0 && leading_minor > 0 && (D == 2 || _acq_tensor_determinant(tensor) > 0) ||
        throw(ArgumentError("composite permittivity tensor must be strictly positive definite"))
    has_cross_terms && return tensor
    return _acq_canonical_diagonal(ntuple(d -> tensor[d][d], Val(D)))
end

function _acq_material_entry(value, ::Val{D}) where {D}
    value isa Tuple || return _acq_relative_permittivity(value)
    if value isa NTuple{D,NTuple{D,Real}}
        return _acq_canonical_tensor(map(row -> map(_acq_tensor_component, row), value))
    end
    value isa NTuple{D,Real} || throw(
        ArgumentError("composite permittivity requires a diagonal or square tensor in mesh axes"),
    )
    return _acq_canonical_diagonal(map(_acq_relative_permittivity, value))
end

function _acq_material_entry(value::AbstractMatrix, ::Val{D}) where {D}
    Base.require_one_based_indexing(value)
    size(value) == (D, D) ||
        throw(DimensionMismatch("composite permittivity tensor shape must match mesh dimension"))
    tensor = ntuple(Val(D)) do d
        ntuple(e -> _acq_tensor_component(value[d, e]), Val(D))
    end
    return _acq_canonical_tensor(tensor)
end

_acq_orthotropic_material(::Nothing) = false
_acq_orthotropic_material(::Dict{K,V}) where {K,V} = V <: Tuple{Vararg{_CompositeQ}}
_acq_full_tensor_material(::Nothing) = false
_acq_full_tensor_material(::Dict{K,V}) where {K,V} = V <: Tuple{Vararg{Tuple}}

@inline _acq_normal_displacement(value::_CompositeQ, field, axis) = value * field[axis]
@inline _acq_normal_displacement(values::NTuple{D,_CompositeQ}, field, axis) where {D} =
    values[axis] * field[axis]
# Field queries pad missing spatial components to three. The material
# row supplies exactly the components represented in the physical mesh.
@inline _acq_normal_displacement(tensor::_AcqFullPermittivity, field, axis) =
    sum(pair -> first(pair) * last(pair), zip(tensor[axis], field))

_acq_diagonal_material(value::_CompositeQ, ::Val{D}) where {D} = ntuple(_ -> value, Val(D))
_acq_diagonal_material(value::NTuple{D,_CompositeQ}, ::Val{D}) where {D} = value

_acq_tensor_material(value::_AcqPermittivityTensor{D}, ::Val{D}) where {D} = value
function _acq_tensor_material(value, dimension::Val{D}) where {D}
    diagonal = _acq_diagonal_material(value, dimension)
    return ntuple(Val(D)) do d
        ntuple(e -> d == e ? diagonal[d] : zero(_CompositeQ), Val(D))
    end
end

function _acq_material_regions(mesh::CartesianAMRHierarchy{D}, profile) where {D}
    profile === nothing && return nothing
    address_type = Tuple{Int,NTuple{D,Int}}
    if !(profile isa AbstractVector)
        value = _acq_material_entry(profile, Val(D))
        value isa _CompositeQ && isone(value) && return nothing
        regions = Dict{address_type,typeof(value)}()
        for base in CartesianIndices(mesh.nbase)
            regions[(0, Tuple(base))] = value
        end
        return regions
    end
    Base.require_one_based_indexing(profile)
    length(profile) == length(mesh.addresses) ||
        throw(DimensionMismatch("composite permittivity requires one value per leaf"))
    diagonal_type = NTuple{D,_CompositeQ}
    tensor_type = _AcqPermittivityTensor{D}
    coefficients = Union{_CompositeQ,diagonal_type,tensor_type}[
        _acq_material_entry(profile[k], Val(D)) for k in eachindex(mesh.addresses)
    ]
    all(value -> value isa _CompositeQ && isone(value), coefficients) && return nothing
    entries = zip(mesh.addresses, coefficients)
    regions = if any(value -> value isa tensor_type, coefficients)
        Dict{address_type,tensor_type}(
            address => _acq_tensor_material(value, Val(D)) for (address, value) in entries
        )
    elseif any(value -> value isa diagonal_type, coefficients)
        Dict{address_type,diagonal_type}(
            address => _acq_diagonal_material(value, Val(D)) for (address, value) in entries
        )
    else
        Dict{address_type,_CompositeQ}(address => (value::_CompositeQ) for (address, value) in entries)
    end
    # Discard refinement used solely for field resolution and balance.
    # The remaining addresses describe the same material on any legal mesh.
    for i in reverse(eachindex(mesh.refinements))
        parent = mesh.refinements[i]
        children = _camr_children(parent)
        value = get(regions, first(children), nothing)
        value === nothing && continue
        all(child -> get(regions, child, nothing) == value, children) || continue
        foreach(child -> delete!(regions, child), children)
        regions[parent] = value
    end
    return regions
end

function _acq_material_value(regions, address)
    while true
        value = get(regions, address, nothing)
        value === nothing || return value
        iszero(first(address)) && return nothing
        address = _camr_parent(address)
    end
end

_acq_material_coefficients(mesh, ::Nothing) = nothing
function _acq_material_coefficients(mesh, regions::Dict{K,V}) where {K,V}
    coefficients = Vector{V}(undef, length(mesh.addresses))
    for (i, address) in enumerate(mesh.addresses)
        value = _acq_material_value(regions, address)
        value === nothing &&
            throw(ArgumentError("composite leaf would merge distinct dielectric regions"))
        coefficients[i] = value
    end
    return coefficients
end

function _acq_element(lower::NTuple{D}, upper, directions = 1:D) where {D}
    bits = _camr_bits(Val(D))
    h = ntuple(d -> upper[d] - lower[d], D)
    K = Matrix{_CompositeQ}(undef, length(bits), length(bits))
    for (a, aa) in enumerate(bits), (b, bb) in enumerate(bits)
        value = zero(_CompositeQ)
        for d in directions
            term = ((iszero(aa[d]) ? -1 : 1) * (iszero(bb[d]) ? -1 : 1)) / h[d]
            for j = 1:D
                j == d && continue
                term *= h[j] * (aa[j] == bb[j] ? 2 : 1) / 6
            end
            value += term
        end
        K[a, b] = value
    end
    return K
end

function _acq_cross_element(lower::NTuple{D}, upper, d, e) where {D}
    bits = _camr_bits(Val(D))
    h = ntuple(j -> upper[j] - lower[j], D)
    K = Matrix{_CompositeQ}(undef, length(bits), length(bits))
    for (a, aa) in enumerate(bits), (b, bb) in enumerate(bits)
        # In each derivative axis the length cancels the derivative's inverse
        # length, leaving a signed integral of the other basis factor, ±1/2.
        sign_de = aa[d] == bb[e] ? 1 : -1
        sign_ed = aa[e] == bb[d] ? 1 : -1
        term = BigInt(sign_de + sign_ed) // 4
        for j = 1:D
            (j == d || j == e) && continue
            term *= h[j] * (aa[j] == bb[j] ? 2 : 1) / 6
        end
        K[a, b] = term
    end
    return K
end

_acq_tangential_axes(::Val{D}, normal) where {D} = ntuple(k -> k < normal ? k : k + 1, Val(D - 1))

_acq_neumann_mean(value::_CompositeQ) = value
_acq_neumann_mean(values::NTuple{N,_CompositeQ}) where {N} = sum(values) / N

_acq_neumann_total(mesh::CartesianAMRHierarchy, ::Nothing) = zero(_CompositeQ)
function _acq_neumann_total(mesh::CartesianAMRHierarchy{D}, flux) where {D}
    lengths = map(_exact_rational, mesh.L)
    volume = prod(lengths)
    return sum(1:D) do d
        lower, upper = map(_acq_neumann_mean, flux[d])
        return (lower + upper) * volume / lengths[d]
    end
end
_acq_neumann_total(data::_AdaptiveQ1Data) =
    data.neumann_load === nothing ? zero(_CompositeQ) : sum(data.neumann_load)

_acq_neumann_face_values(value::_CompositeQ, face, lengths) = value
function _acq_neumann_face_values(
    corners::NTuple{N,_CompositeQ},
    face::_CartesianAMRFace{D},
    lengths,
) where {N,D}
    axes = _acq_tangential_axes(Val(D), face.axis)
    lower = map(d -> face.lower[d] / lengths[d], axes)
    upper = map(d -> face.upper[d] / lengths[d], axes)
    return ntuple(Val(N)) do vertex
        point = ntuple(Val(D - 1)) do k
            return iszero((vertex - 1) & (1 << (k - 1))) ? lower[k] : upper[k]
        end
        return _acq_corner_value(corners, point)
    end
end

function _acq_neumann_weights(value::_CompositeQ, area, ::Val{F}) where {F}
    count = 1 << F
    nodal = value * area / count
    return ntuple(_ -> nodal, Val(count))
end
function _acq_neumann_weights(values::NTuple{N,_CompositeQ}, area, ::Val{F}) where {N,F}
    # The tensor product of the normalized linear mass entries is 1/6^F
    # times a factor of two per matching tangential endpoint.
    scale = area / 6^F
    return ntuple(Val(N)) do vertex
        weighted = sum(1:N) do corner
            matches = F - count_ones((vertex - 1) ⊻ (corner - 1))
            return values[corner] * (1 << matches)
        end
        return scale * weighted
    end
end

_acq_neumann_load(mesh::CartesianAMRHierarchy, ::Nothing) = nothing
function _acq_neumann_load(mesh::CartesianAMRHierarchy{D}, flux) where {D}
    load = fill(zero(_CompositeQ), length(mesh.masters))
    bits = _camr_bits(Val(D))
    lengths = map(_exact_rational, mesh.L)
    for face in mesh.faces
        d = face.axis
        mesh.neumann_axes[d] || continue
        lower = iszero(face.left)
        lower || iszero(face.right) || continue
        side, leaf = lower ? (1, face.right) : (2, face.left)
        density = flux[d][side]
        density isa _CompositeQ && iszero(density) && continue
        values = _acq_neumann_face_values(density, face, lengths)
        nodal = _acq_neumann_weights(values, face.area, Val(D - 1))
        # The restricted cell-corner order is the tangential tensor order.
        # Scatter through the same transpose as the volume source, including
        # Neumann and conducting face intersections.
        face_vertex = 0
        for (a, vertex) in enumerate(mesh.corners[leaf])
            bits[a][d] == side - 1 || continue
            face_vertex += 1
            for (master, weight) in mesh.rows[vertex]
                load[master] += weight * nodal[face_vertex]
            end
        end
    end
    sum(load) == _acq_neumann_total(mesh, flux) ||
        throw(ArgumentError("composite Q1 Neumann trace lost its exact boundary integral"))
    return load
end
_acq_stencil_basis_cache(::Type{_CompositeQ}) = Dict{Int,Matrix{_CompositeQ}}()
_acq_stencil_basis_cache(::Type{NTuple{D,_CompositeQ}}) where {D} =
    Dict{Int,NTuple{D,Matrix{_CompositeQ}}}()
function _acq_stencil_basis_cache(::Type{C}) where {C<:_AcqFullPermittivity}
    count = length(_acq_tensor_axes(Val(fieldcount(C))))
    return Dict{Int,NTuple{count,Matrix{_CompositeQ}}}()
end

_acq_stencil_basis(lower, upper, ::_CompositeQ) = _acq_element(lower, upper)
_acq_stencil_basis(lower, upper, ::NTuple{D,_CompositeQ}) where {D} =
    ntuple(d -> _acq_element(lower, upper, d:d), Val(D))

function _acq_stencil_basis(lower, upper, tensor::_AcqFullPermittivity)
    return map(_acq_tensor_axes(Val(length(tensor)))) do (d, e)
        d == e ? _acq_element(lower, upper, d:d) : _acq_cross_element(lower, upper, d, e)
    end
end

_acq_weighted_stencil(element::Matrix{_CompositeQ}, coefficient::_CompositeQ) =
    isone(coefficient) ? element : coefficient * element
function _acq_weighted_stencil(
    parts::NTuple{D,Matrix{_CompositeQ}},
    coefficient::NTuple{D,_CompositeQ},
) where {D}
    weighted = similar(first(parts))
    for i in eachindex(weighted)
        weighted[i] = sum(d -> coefficient[d] * parts[d][i], 1:D)
    end
    return weighted
end

function _acq_weighted_stencil(parts, tensor::_AcqFullPermittivity)
    weights = map(_acq_tensor_axes(Val(length(tensor)))) do (d, e)
        tensor[d][e]
    end
    return _acq_weighted_stencil(parts, weights)
end

function _acq_stencils(mesh, coefficients)
    # Cache the scalar geometric stencil or its gradient blocks by level
    # and reuse one weighted stencil per level and material.
    coefficient_type = coefficients === nothing ? _CompositeQ : eltype(coefficients)
    by_level = _acq_stencil_basis_cache(coefficient_type)
    by_material = Dict{Tuple{Int,coefficient_type},Int}()
    stencils = Matrix{_CompositeQ}[]
    stencil_index = Vector{Int}(undef, length(mesh.addresses))
    unit = one(_CompositeQ)
    for (k, (level, _)) in enumerate(mesh.addresses)
        coefficient = coefficients === nothing ? unit : coefficients[k]
        stencil_index[k] = get!(by_material, (level, coefficient)) do
            basis = get!(by_level, level) do
                _acq_stencil_basis(mesh.lower[k], mesh.upper[k], coefficient)
            end
            push!(stencils, _acq_weighted_stencil(basis, coefficient))
            length(stencils)
        end
    end
    return stencils, stencil_index
end

function _acq_data(mesh, gradient, corners = nothing, material = nothing, flux = nothing)
    coefficients = _acq_material_coefficients(mesh, material)
    stencils, stencil_index = _acq_stencils(mesh, coefficients)
    diagonal = fill(zero(_CompositeQ), length(mesh.free))
    for k in eachindex(stencil_index)
        stencil = stencils[stencil_index[k]]
        vertices = mesh.corners[k]
        for (a, raw_a) in enumerate(vertices), (b, raw_b) in enumerate(vertices)
            coefficient = stencil[a, b]
            for (master_a, pa) in mesh.rows[raw_a], (master_b, pb) in mesh.rows[raw_b]
                master_a == master_b || continue
                f = mesh.free_index[master_a]
                iszero(f) || (diagonal[f] += pa * coefficient * pb)
            end
        end
    end
    all(>(zero(_CompositeQ)), diagonal) ||
        throw(ArgumentError("composite free Q1 diagonal is not positive"))
    electrode =
        _acq_electrode(mesh, stencils, stencil_index, gradient, corners, material !== nothing)
    return _AdaptiveQ1Data(
        mesh,
        stencils,
        stencil_index,
        diagonal,
        maximum(diagonal),
        electrode,
        coefficients,
        _acq_neumann_load(mesh, flux),
    )
end
function _acq_validate(data, mesh, gradient, corners = nothing, material = nothing, flux = nothing)
    data.mesh === mesh || throw(ArgumentError("composite Q1 operator mesh binding changed"))
    expected = _acq_data(mesh, gradient, corners, material, flux)
    isequal(data.stencils, expected.stencils) &&
        isequal(data.stencil_index, expected.stencil_index) &&
        isequal(data.diagonal, expected.diagonal) &&
        isequal(data.permittivity, expected.permittivity) &&
        isequal(data.neumann_load, expected.neumann_load) &&
        data.scale == expected.scale &&
        _acq_same_electrode(data.electrode, expected.electrode) ||
        throw(ArgumentError("composite original Q1 operator cache changed"))
    return nothing
end
function _acq_master_potential(mesh, phi)
    length(phi) == length(mesh.free) ||
        throw(DimensionMismatch("composite free potential length differs"))
    out = fill(zero(_CompositeQ), length(mesh.masters))
    for (f, master) in enumerate(mesh.free)
        out[master] = _exact_rational(phi[f])
    end
    return out
end
function _acq_expand(mesh, u)
    return [
        sum(pair -> pair.second * u[pair.first], row; init = zero(_CompositeQ)) for row in mesh.rows
    ]
end
_acq_raw_potential(mesh::CartesianAMRHierarchy, phi) =
    _acq_expand(mesh, _acq_master_potential(mesh, phi))

function _acq_raw_potential(data::_AdaptiveQ1Data, phi)
    raw = _acq_raw_potential(data.mesh, phi)
    data.electrode === nothing || map!(+, raw, raw, data.electrode.raw)
    return raw
end
function _acq_apply(mesh, stencils, stencil_index, u)
    length(u) == length(mesh.masters) ||
        throw(DimensionMismatch("composite master operand length differs"))
    raw = _acq_expand(mesh, u)
    out = fill(zero(_CompositeQ), length(mesh.masters))
    for k in eachindex(stencil_index)
        stencil = stencils[stencil_index[k]]
        vertices = mesh.corners[k]
        for (a, v) in enumerate(vertices)
            value = sum(
                b -> stencil[a, b] * raw[vertices[b]],
                eachindex(vertices);
                init = zero(_CompositeQ),
            )
            for (master, coefficient) in mesh.rows[v]
                out[master] += coefficient * value
            end
        end
    end
    return out
end
_acq_apply(data::_AdaptiveQ1Data, u) = _acq_apply(data.mesh, data.stencils, data.stencil_index, u)

function _acq_electrode(
    mesh::CartesianAMRHierarchy{D},
    stencils,
    stencil_index,
    gradient,
    ::Nothing,
    dielectric,
) where {D}
    all(iszero, gradient) && return nothing
    slope = map(_exact_rational, gradient)
    voltage(point) = sum(d -> slope[d] * point[d], 1:D)
    energy = dielectric ? nothing : prod(_exact_rational, mesh.L) * sum(abs2, slope) / 2
    return _acq_electrode_lift(mesh, stencils, stencil_index, voltage, energy)
end

@inline _acq_corner_value(value::Tuple{_CompositeQ}, ::Tuple{}) = only(value)
@inline function _acq_corner_value(corners::NTuple{N,_CompositeQ}, x::Tuple) where {N}
    # Collapse consecutive pairs along the next axis. Each Q1 blend uses
    # one exact multiplication, including when it evaluates a cloud mean.
    value = ntuple(Val(N ÷ 2)) do i
        low, high = corners[2i-1], corners[2i]
        low + first(x) * (high - low)
    end
    return _acq_corner_value(value, Base.tail(x))
end

function _acq_electrode(
    mesh::CartesianAMRHierarchy{D},
    stencils,
    stencil_index,
    _,
    corners::Tuple,
    dielectric,
) where {D}
    lengths = map(_exact_rational, mesh.L)
    values = map(_exact_rational, corners)
    voltage(point) = _acq_corner_value(values, map(/, point, lengths))
    # The profile is an exact Q1 polynomial on the complete box. Its
    # vacuum energy can therefore also be integrated on one box element.
    energy = if dielectric
        nothing
    else
        box = _acq_element(ntuple(_ -> zero(_CompositeQ), D), lengths)
        sum(values[a] * box[a, b] * values[b] for a in eachindex(values), b in eachindex(values)) / 2
    end
    return _acq_electrode_lift(mesh, stencils, stencil_index, voltage, energy)
end

function _acq_electrode_lift(mesh, stencils, stencil_index, voltage, vacuum_energy)
    dielectric = vacuum_energy === nothing
    trace = map(voltage, mesh.vertices)
    master = trace[mesh.masters]
    if dielectric
        # The voltage fixes only conductor masters. The same weighted solve
        # determines all remaining values, including the response to the drive.
        z = zero(_CompositeQ)
        for i in mesh.free
            master[i] = z
        end
    end
    raw = _acq_expand(mesh, master)
    valid_trace = if dielectric
        lengths = map(_exact_rational, mesh.L)
        all(eachindex(mesh.vertices)) do i
            point = mesh.vertices[i]
            grounded = any(
                d ->
                    _camr_grounded_axis(mesh, d) &&
                        (iszero(point[d]) || point[d] == lengths[d]),
                eachindex(lengths),
            )
            !grounded || raw[i] == trace[i]
        end
    else
        raw == trace
    end
    valid_trace || throw(ArgumentError("electrode voltage violates a composite constraint"))
    reaction = _acq_apply(mesh, stencils, stencil_index, master)
    dielectric ||
        all(i -> iszero(reaction[i]), mesh.free) ||
        throw(ArgumentError("electrode voltage is not discrete harmonic"))
    energy = sum(i -> master[i] * reaction[i], eachindex(master)) / 2
    energy >= 0 && (dielectric || energy == vacuum_energy) ||
        throw(ArgumentError("electrode voltage lost its exact lift energy"))
    return _AdaptiveQ1Electrode(master, raw, reaction, energy)
end

_acq_same_electrode(a, b) = a === nothing && b === nothing
_acq_same_electrode(a::_AdaptiveQ1Electrode, b::_AdaptiveQ1Electrode) =
    a.master == b.master &&
    a.raw == b.raw &&
    a.reaction == b.reaction &&
    a.field_energy == b.field_energy

_acq_electrode_pairing(e::_AdaptiveQ1Electrode, source) =
    sum(i -> e.master[i] * source[i], eachindex(source); init = zero(_CompositeQ))
function _acq_electrode_energy(data, phi, source)
    data.electrode === nothing && return zero(_CompositeQ)
    data.permittivity === nothing && return _acq_electrode_pairing(data.electrode, source)
    reaction, _ = _acq_residual(data, phi, source)
    # Only conductor entries of the dielectric lift are nonzero.
    return -_acq_electrode_pairing(data.electrode, reaction)
end
_acq_free_apply(data, phi) = _acq_apply(data, _acq_master_potential(data.mesh, phi))[data.mesh.free]
struct _AdaptiveQ1Operator{T,O}
    data::O
end
struct _AdaptiveQ1Jacobi{T,O}
    data::O
end
Base.size(A::_AdaptiveQ1Operator) = (length(A.data.diagonal), length(A.data.diagonal))
Base.size(A::_AdaptiveQ1Jacobi) = (length(A.data.diagonal), length(A.data.diagonal))
Base.size(A::Union{_AdaptiveQ1Operator,_AdaptiveQ1Jacobi}, d::Integer) =
    d <= 2 ? length(A.data.diagonal) : 1
Base.eltype(::_AdaptiveQ1Operator{T}) where {T} = T
Base.eltype(::_AdaptiveQ1Jacobi{T}) where {T} = T
function LinearAlgebra.mul!(out::Vector{T}, A::_AdaptiveQ1Operator{T}, input::Vector{T}) where {T}
    value = _acq_free_apply(A.data, input)
    for i in eachindex(out)
        out[i] = _from_exact(T, value[i] / A.data.scale)
        isfinite(out[i]) || throw(ArgumentError("composite Q1 matvec exceeds represented range"))
    end
    return out
end
function LinearAlgebra.mul!(out::Vector{T}, A::_AdaptiveQ1Jacobi{T}, input::Vector{T}) where {T}
    for i in eachindex(out)
        out[i] = _from_exact(T, _exact_rational(input[i]) * A.data.scale / A.data.diagonal[i])
        isfinite(out[i]) ||
            throw(ArgumentError("composite Q1 preconditioner exceeds represented range"))
    end
    return out
end
function _acq_residual(data, phi, source)
    all = _acq_apply(data, _acq_master_potential(data.mesh, phi)) - source
    data.electrode === nothing || map!(+, all, all, data.electrode.reaction)
    data.neumann_load === nothing || map!(+, all, all, data.neumann_load)
    return all, all[data.mesh.free]
end
function _acq_charge_rhs(data, source)
    electrode = data.electrode
    # div(D)=rho and D=-epsilon*grad(phi) give K*phi = source - integral(D⋅n N_i).
    rhs = data.neumann_load === nothing ? source : source - data.neumann_load
    return electrode === nothing || data.permittivity === nothing ? rhs : rhs - electrode.reaction
end
_acq_charge_norm(data, rhs) = _acq_max(_camr_has_gauge(data.mesh) ? rhs : view(rhs, data.mesh.free))
_acq_charge_target(norm, rtol, atol) = _exact_rational(atol) + _exact_rational(rtol) * norm
function _acq_solve(
    data::_AdaptiveQ1Data{M},
    source::Vector{_CompositeQ},
    rtol::T,
    atol::T,
    maxiter::Int,
) where {T,M}
    # A grounded face makes its free block coercive. Without one, fix the
    # origin but still admit the original residual on all masters.
    has_gauge = _camr_has_gauge(data.mesh)
    charge_rhs = _acq_charge_rhs(data, source)
    has_gauge &&
        !iszero(sum(charge_rhs)) &&
        throw(ArgumentError("ungrounded Q1 volume charge must equal the prescribed outward flux"))
    n = length(data.diagonal)
    iterations = iszero(maxiter) ? Base.checked_mul(2, n) : maxiter
    norm = _acq_charge_norm(data, charge_rhs)
    target = _acq_charge_target(norm, rtol, atol)
    divisor = data.scale * (has_gauge ? n : 1)
    scaled = _from_exact(T, target / divisor)
    isfinite(scaled) ||
        throw(ArgumentError("composite Q1 scaled tolerance exceeds represented range"))
    _exact_rational(scaled) > target / divisor && (scaled = prevfloat(scaled))
    rhs = [_from_exact(T, charge_rhs[master] / data.scale) for master in data.mesh.free]
    all(isfinite, rhs) ||
        throw(ArgumentError("composite Q1 scaled source exceeds represented range"))
    solver = Krylov.CgWorkspace(n, n, Vector{T})
    operator = _AdaptiveQ1Operator{T,typeof(data)}(data)
    jacobi = _AdaptiveQ1Jacobi{T,typeof(data)}(data)
    Krylov.cg!(
        solver,
        operator,
        rhs;
        M = jacobi,
        ldiv = false,
        radius = zero(T),
        linesearch = false,
        history = false,
        rtol = zero(T),
        atol = scaled,
        itmax = iterations,
    )
    phi = copy(Krylov.solution(solver))
    all(isfinite, phi) || throw(ArgumentError("composite Q1 potential is nonfinite"))
    residual, free = _acq_residual(data, phi, source)
    admitted = has_gauge ? residual : free
    valid =
        solver.stats.solved &&
        !solver.stats.inconsistent &&
        !solver.stats.indefinite &&
        _acq_max(admitted) <= target
    valid || throw(
        ArgumentError(
            "composite Q1 solve failed original residual/status admission: $(solver.stats.status), residual=$(_acq_max(admitted)), target=$target",
        ),
    )
    report = AdaptiveCompositeESSolveReport{T}(
        solver.stats.niter,
        solver.stats.status,
        true,
        _acq_max(admitted),
        norm,
        target,
        data.scale,
    )
    return phi, report
end
function _acq_report(data, phi, source, report, rtol::T, atol::T, maxiter) where {T}
    has_gauge = _camr_has_gauge(data.mesh)
    charge_rhs = _acq_charge_rhs(data, source)
    has_gauge &&
        !iszero(sum(charge_rhs)) &&
        throw(
            ArgumentError(
                "ungrounded Q1 receipt volume charge must equal the prescribed outward flux",
            ),
        )
    report isa AdaptiveCompositeESSolveReport{T} ||
        throw(ArgumentError("composite solve receipt type differs"))
    all_residual, free_residual = _acq_residual(data, phi, source)
    residual = has_gauge ? all_residual : free_residual
    norm = _acq_charge_norm(data, charge_rhs)
    target = _acq_charge_target(norm, rtol, atol)
    limit = iszero(maxiter) ? Base.checked_mul(2, length(phi)) : maxiter
    report.solved &&
        0 <= report.iterations <= limit &&
        !isempty(report.status) &&
        all(
            _sce_q_finite,
            (report.max_residual, report.source_norm, report.tolerance, report.scale),
        ) &&
        report.max_residual == _acq_max(residual) <= target &&
        report.source_norm == norm &&
        report.tolerance == target &&
        report.scale == data.scale || throw(
        ArgumentError("composite solve receipt does not match original represented field/source"),
    )
    return nothing
end
function _acq_energy(data, phi)
    u = _acq_master_potential(data.mesh, phi)
    image = _acq_apply(data, u)
    self = sum(i -> u[i] * image[i], eachindex(u); init = zero(_CompositeQ)) / 2
    electrode = data.electrode
    electrode === nothing && return self
    # For the original harmonic lift the cross term vanishes. The
    # dielectric lift requires its actual off-diagonal work.
    cross =
        data.permittivity === nothing ? zero(_CompositeQ) :
        sum(i -> u[i] * electrode.reaction[i], data.mesh.free; init = zero(_CompositeQ))
    return self + cross + electrode.field_energy
end
function _acq_field(mesh::CartesianAMRHierarchy{D}, raw, k::Int, x) where {D}
    bits = _camr_bits(Val(D))
    return ntuple(3) do d
        d > D && return zero(_CompositeQ)
        value = zero(_CompositeQ)
        for (a, vertex) in enumerate(mesh.corners[k])
            coefficient =
                (iszero(bits[a][d]) ? -one(_CompositeQ) : one(_CompositeQ)) /
                (mesh.upper[k][d] - mesh.lower[k][d])
            for j = 1:D
                j == d && continue
                coefficient *=
                    iszero(bits[a][j]) ?
                    (mesh.upper[k][j] - x[j]) / (mesh.upper[k][j] - mesh.lower[k][j]) :
                    (x[j] - mesh.lower[k][j]) / (mesh.upper[k][j] - mesh.lower[k][j])
            end
            value -= raw[vertex] * coefficient
        end
        return value
    end
end
function _acq_box_field(
    mesh::CartesianAMRHierarchy{D},
    raw,
    lo,
    hi,
    leaves = _camr_query(mesh, lo, hi),
) where {D}
    total = fill(zero(_CompositeQ), 3)
    covered = zero(_CompositeQ)
    volume = prod(d -> hi[d] - lo[d], 1:D)
    volume > 0 || throw(ArgumentError("composite field averaging box must have positive volume"))
    for k in leaves
        l = ntuple(d -> max(lo[d], mesh.lower[k][d]), D)
        u = ntuple(d -> min(hi[d], mesh.upper[k][d]), D)
        v = prod(d -> u[d] - l[d], 1:D)
        covered += v
        point = ntuple(d -> (l[d] + u[d]) / 2, D)
        E = _acq_field(mesh, raw, k, point)
        for c = 1:3
            total[c] += v * E[c]
        end
    end
    covered == volume ||
        throw(ArgumentError("composite field averaging box is not covered exactly once"))
    return ntuple(c -> total[c] / volume, 3)
end
function _acq_means(data::_AdaptiveQ1Data, mesh::CartesianAMRHierarchy{D,T}, phi) where {D,T}
    raw = _acq_raw_potential(data, phi)
    out = ntuple(_ -> Vector{T}(undef, length(mesh.addresses)), 3)
    for k in eachindex(mesh.addresses)
        mean = _acq_field(mesh, raw, k, ntuple(d -> (mesh.lower[k][d] + mesh.upper[k][d]) / 2, D))
        for c = 1:3
            out[c][k] = _from_exact(T, mean[c])
            isfinite(out[c][k]) ||
                throw(ArgumentError("composite mean electric field exceeds represented range"))
        end
    end
    return out
end
