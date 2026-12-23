"""
    NonuniformYeeGrid(nodes)

One-dimensional homogeneous PEC Yee mesh from strictly increasing ordinary
Float32 or Float64 coordinates starting at zero. The mesh owns the represented
nodes and their exact cell and nodal dual widths. Compatible implicit PIC uses
these actual metrics and retains both boundary nodes.
"""
struct NonuniformYeeGrid{T<:Union{Float32,Float64}}
    n::Tuple{Int}
    L::Tuple{T}
    periodic::Tuple{Bool}
    _nodes::Vector{T}
    _x::Vector{Rational{BigInt}}
    _width::Vector{Rational{BigInt}}
    _dual::Vector{Rational{BigInt}}

    function NonuniformYeeGrid(nodes::AbstractVector{T}) where {T<:Union{Float32,Float64}}
        Base.require_one_based_indexing(nodes)
        length(nodes) >= 3 && all(isfinite, nodes) && iszero(first(nodes)) || throw(
            ArgumentError("nonuniform Yee requires at least three finite nodes starting at zero"),
        )
        stored = Vector{T}(undef, length(nodes))
        copyto!(stored, nodes)
        stored[1] = zero(T)
        x = map(_exact_rational, stored)
        width = diff(x)
        all(>(0), width) || throw(ArgumentError("nonuniform Yee nodes must strictly increase"))
        dual = [
            i == 1 ? first(width) / 2 :
            i > length(width) ? last(width) / 2 : (width[i-1] + width[i]) / 2 for
            i in eachindex(x)
        ]
        return new{T}((length(width),), (last(stored),), (false,), stored, x, width, dual)
    end
end

@inline _yee_shape(g::NonuniformYeeGrid, electric::Bool, component::Int) =
    (g.n[1] + Int(_yee_node(electric, component, 1)),)

function YeeFields(g::NonuniformYeeGrid{T}) where {T}
    return YeeFields{1,T}(
        ntuple(c -> zeros(T, _yee_shape(g, true, c)), 3),
        ntuple(c -> zeros(T, _yee_shape(g, false, c)), 3),
    )
end

function yee_coordinates(g::NonuniformYeeGrid{T}, field::Symbol, component::Integer) where {T}
    electric = _yee_electric(field)
    1 <= component <= 3 || throw(ArgumentError("component must be 1, 2, or 3"))
    nodes = _yee_node(electric, Int(component), 1)
    return (
        nodes ? copy(g._nodes) :
        [_from_exact(T, g._x[i] + g._width[i] / 2) for i in eachindex(g._width)],
    )
end

function _yee_check_shape(fields, g::NonuniformYeeGrid{T}, electric::Bool) where {T}
    length(fields) == 3 || throw(DimensionMismatch("a Yee vector has three components"))
    for c = 1:3
        fields[c] isa StridedVector{T} || throw(
            ArgumentError("nonuniform Yee fields require CPU strided vectors at grid precision"),
        )
        size(fields[c]) == _yee_shape(g, electric, c) ||
            throw(DimensionMismatch("nonuniform Yee component $c has the wrong shape"))
        Base.require_one_based_indexing(fields[c])
    end
    return nothing
end

function _yee_validate_fields(fields::YeeFields, g::NonuniformYeeGrid)
    _yee_check_shape(fields.E, g, true)
    _yee_check_shape(fields.B, g, false)
    all(_yee_all_finite, (fields.E..., fields.B...)) ||
        throw(ArgumentError("nonuniform Yee fields must be finite"))
    return nothing
end

@inline _yee_nonuniform_endpoint_zero(a) = iszero(first(a)) && iszero(last(a))

function _yee_validate_electric_pec(components, ::NonuniformYeeGrid)
    all(_yee_nonuniform_endpoint_zero, (components[2], components[3])) ||
        throw(ArgumentError("nonuniform PEC requires zero tangential electric data"))
    return nothing
end

function _yee_validate_pec(fields::YeeFields, g::NonuniformYeeGrid)
    _yee_validate_electric_pec(fields.E, g)
    _yee_nonuniform_endpoint_zero(fields.B[1]) ||
        throw(ArgumentError("nonuniform PEC requires zero normal magnetic data"))
    return nothing
end

function apply_yee_pec!(fields::YeeFields, g::NonuniformYeeGrid{T}) where {T}
    _yee_check_shape(fields.E, g, true)
    _yee_check_shape(fields.B, g, false)
    _yee_check_independent_arrays((fields.E..., fields.B...))
    for component in (fields.E[2], fields.E[3], fields.B[1])
        component[1] = component[end] = zero(T)
    end
    return fields
end

function _yee_difference_of(
    number::N,
    a,
    I::CartesianIndex{1},
    axis,
    g::NonuniformYeeGrid,
    forward,
) where {N}
    (axis == 1 && (forward || 1 < I[1] <= g.n[1])) || return number(false)
    i = I[1]
    if forward
        return (number(a[i+1]) - number(a[i])) / number(g._width[i])
    end
    return (number(a[i]) - number(a[i-1])) / number(g._dual[i])
end
