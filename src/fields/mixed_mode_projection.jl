# Direct solution of the mixed Hall constraint system G c = d with the smallest SBP norm.
#
# The normal faces are fixed and the norm depends on x only, so each transverse Fourier mode
# is independent. With D the SBP derivative times dx, κ the transverse wavenumber times dx
# and Q the norm (1/2, 1, …, 1, 1/2), a mode of the correction (cx, cy, cz) obeys
#
#     D cx + i(κy cy + κz cz) = d   on every node,     i(κy cz - κz cy) = g   on both faces,
#
# with cx = 0 on both faces. Eliminating the tangential part gives
# (DᵀQD + |κ|²Q) cx = DᵀQ d on the interior nodes. Its multiplier form is
# (QDQ⁻¹DᵀQ + |κ|²Q) μ = Q d with tangential part -iκμ. Both matrices couple only nodes
# i and i+2, with weight -1/4, so each is two positive path-graph systems.

# Solve (Diagonal(excess) + edge L) v = values for the Laplacian L of the two interleaved
# paths i, i+2, … in `nodes`. The row excess stays explicit, so no step subtracts. A path
# without excess has a constant null vector. Its last value is then set to zero.
function _mixed_path_solve!(
    values::Vector{Complex{T}},
    excess::Vector{T},
    edge::T,
    nodes::UnitRange{Int},
) where {T}
    @inbounds for i = (first(nodes)+2):last(nodes)
        fraction = edge / (excess[i-2] + edge)
        excess[i] += fraction * excess[i-2]
        values[i] += fraction * values[i-2]
    end
    @inbounds for i in reverse(nodes)
        if i + 2 <= last(nodes)
            values[i] = (values[i] + edge * values[i+2]) / (excess[i] + edge)
        else
            values[i] = iszero(excess[i]) ? zero(Complex{T}) : values[i] / excess[i]
        end
    end
    return values
end

struct _MixedModeScratch{T}
    excess::Vector{T}
    normal::Vector{Complex{T}}
    multiplier::Vector{Complex{T}}
end
_MixedModeScratch{T}(nx::Int) where {T} =
    _MixedModeScratch{T}(zeros(T, nx), zeros(Complex{T}, nx), zeros(Complex{T}, nx))
_mixed_mode_arrays(s::_MixedModeScratch) = (s.excess, s.normal, s.multiplier)

# -i a w without the spurious products of a complex multiplication.
@inline _mixed_minus_i(a::T, w::Complex{T}) where {T} = Complex(a * imag(w), -a * real(w))

# On entry x holds the divergence rows and y the normal-current rows on its two face nodes.
# On return (x, y, z) is the spectral correction. `offset` selects one x line.
function _mixed_solve_mode!(
    x::Array{Complex{T}},
    y::Array{Complex{T}},
    z::Array{Complex{T}},
    offset::Int,
    κy::T,
    κz::T,
    scratch::_MixedModeScratch{T},
) where {T}
    nx = size(x, 1)
    (; excess, normal, multiplier) = scratch
    largest = max(abs(κy), abs(κz))
    uniform = iszero(largest)
    uy, uz = uniform ? (zero(T), zero(T)) : (κy / largest, κz / largest)
    square = uy^2 + uz^2
    # Rows with |κ| > 1 are divided by its square so that no coefficient overflows.
    ratio = inv(max(one(T), largest))
    edge = ratio^2 / 4
    mass = (largest * ratio)^2 * square
    half = ratio^2 / 2
    @inbounds for i = 2:(nx-1)
        normal[i] = (x[offset+i-1] - x[offset+i+1]) * half
        # The fixed faces add one edge to nodes 3 and nx-2. The one-sided face rows
        # add two to nodes 2 and nx-1.
        walls = 2 * (i == 2) + (i == 3) + 2 * (i == nx - 1) + (i == nx - 2)
        excess[i] = mass + walls * edge
    end
    _mixed_path_solve!(normal, excess, edge, 2:(nx-1))
    @inbounds if uniform
        fill!(multiplier, zero(Complex{T}))
    else
        for i = 1:nx
            q = i == 1 || i == nx ? one(T) / 2 : one(T)
            excess[i] = q * mass
            multiplier[i] = q * x[offset+i]
        end
        _mixed_path_solve!(multiplier, excess, edge, 1:nx)
    end
    low, high = y[offset+1], y[offset+nx]
    @inbounds for i = 1:nx
        x[offset+i] = i == 1 || i == nx ? zero(Complex{T}) : normal[i]
        y[offset+i] = _mixed_minus_i(κy * ratio * ratio, multiplier[i])
        z[offset+i] = _mixed_minus_i(κz * ratio * ratio, multiplier[i])
    end
    uniform && return nothing
    face = inv(largest * square)
    for (i, current) in ((1, low), (nx, high))
        y[offset+i] -= _mixed_minus_i(uz * face, current)
        z[offset+i] += _mixed_minus_i(uy * face, current)
    end
    return nothing
end

# The transverse axes of the arrays follow the one or two scaled wavenumber vectors.
function _mixed_solve_modes!(x, y, z, κ::Tuple{Vararg{Vector{T}}}, scratch) where {T}
    size(x) == size(y) == size(z) == (length(scratch.excess), map(length, κ)...) ||
        throw(DimensionMismatch("mixed projection mode storage changed"))
    for (column, I) in enumerate(CartesianIndices(map(eachindex, κ)))
        κz = length(κ) == 2 ? κ[end][I[end]] : zero(T)
        _mixed_solve_mode!(x, y, z, (column - 1) * size(x, 1), κ[1][I[1]], κz, scratch)
    end
    return nothing
end

# Sums over each transverse null class of the weighted divergence rows on odd and on even x
# nodes, and of the normal-current rows on either face. `sums` has one column per class and
# holds each sum as an unevaluated pair (rows 1:4 and 5:8), because an error here would
# move into a single row. `ranges` are the owned transverse indices.
function _mixed_null_sums!(sums::Matrix{T}, volume, face, ranges, classes) where {T}
    fill!(sums, zero(T))
    nx = size(volume, 1)
    columns = LinearIndices(classes)
    @inbounds for (column, I) in enumerate(CartesianIndices(ranges))
        class = columns[map((i, count) -> mod(i - 1, count) + 1, Tuple(I), classes)...]
        offset = (column - 1) * nx
        for i = 1:nx
            value = volume[offset+i]
            _mixed_pair_add!(sums, iseven(i) + 1, class, i == 1 || i == nx ? value / 2 : value)
        end
        _mixed_pair_add!(sums, 3, class, face[offset+1])
        _mixed_pair_add!(sums, 4, class, face[offset+nx])
    end
    return sums
end

@inline function _mixed_pair_add!(sums, row, class, value)
    old = sums[row, class]
    new = old + value
    part = new - old
    sums[row+4, class] += (old - (new - part)) + (value - part)
    sums[row, class] = new
    return nothing
end

# Give the rows outside the independent set (see `_mixed_retain_constraint_row`) the values
# that make the rounded right-hand side consistent.
function _mixed_balance_rows!(volume, face, sums, ranges, classes)
    nx = size(volume, 1)
    columns = LinearIndices(classes)
    for (column, I) in enumerate(CartesianIndices(ranges))
        all(d -> I[d] <= classes[d], eachindex(classes)) || continue
        class = columns[I]
        offset = (column - 1) * nx
        total(row) = sums[row, class] + sums[row+4, class]
        volume[offset+1] -= 2 * total(1)
        volume[offset+2] -= total(2)
        face[offset+1] -= total(3)
        face[offset+nx] -= total(4)
    end
    return nothing
end

# Power of two that brings the largest row into [1, 2).
_mixed_row_scale(magnitude::T) where {T} = ldexp(one(T), exponent(magnitude))
