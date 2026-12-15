# domain_decomposition.jl (§5.3 parallel/)
#
# Logical Cartesian rank decomposition used by the particle-migration core. This
# is transport-agnostic: the same rank/bounds/destination rules are exercised in
# serial tests and can be called from an MPI layer without changing particle
# semantics.

"""
    LogicalRankLayout(ranks; periodic=ntuple(_ -> true, length(ranks)))

Cartesian logical-rank layout for a `D`-dimensional physical domain. `ranks[d]`
is the number of subdomains along axis `d`; ranks are 1-based and stored in
column-major order, matching Julia's `LinearIndices`.
"""
struct LogicalRankLayout{D}
    ranks::NTuple{D,Int}
    periodic::NTuple{D,Bool}

    function LogicalRankLayout{D}(ranks, periodic) where {D}
        D >= 1 || throw(ArgumentError("rank layout dimension must be >= 1"))
        counts = convert(NTuple{D,Int}, ranks)
        _checked_rank_product(counts)
        return new{D}(counts, periodic)
    end
end

LogicalRankLayout(ranks::NTuple{D,Int}, periodic::NTuple{D,Bool}) where {D} =
    LogicalRankLayout{D}(ranks, periodic)

function _checked_rank_product(ranks)
    total = 1
    for r in ranks
        r > 0 || throw(ArgumentError("all rank counts must be positive, got $ranks"))
        total <= typemax(Int) ÷ r || throw(ArgumentError("total rank count must fit in Int"))
        total *= r
    end
    return total
end

function LogicalRankLayout(ranks::NTuple{D,<:Integer}; periodic = ntuple(_ -> true, D)) where {D}
    D >= 1 || throw(ArgumentError("rank layout dimension must be >= 1"))
    rr = ntuple(d -> _require_positive_intlike("ranks[$d]", ranks[d]), D)
    length(periodic) == D || throw(ArgumentError("periodic length must equal rank dimension $D"))
    pp = ntuple(d -> Bool(periodic[d]), D)
    return LogicalRankLayout{D}(rr, pp)
end

nranks(layout::LogicalRankLayout) = _checked_rank_product(layout.ranks)

function _check_rank(layout::LogicalRankLayout, rank::Integer)
    1 <= rank <= nranks(layout) ||
        throw(ArgumentError("rank must be in 1:$(nranks(layout)), got $rank"))
    r = Int(rank)
    return r
end

function _rank_coordinate(name::AbstractString, coord::Integer, index::Union{Nothing,Int} = nothing)
    if !(typemin(Int) <= coord <= typemax(Int))
        label = index === nothing ? name : "$name[$index]"
        throw(ArgumentError("$label must fit in Int"))
    end
    return Int(coord)
end

"""
    rank_coords(layout, rank) -> NTuple{D,Int}

Return the 1-based Cartesian coordinate of `rank` in `layout`.
"""
function rank_coords(layout::LogicalRankLayout{D}, rank::Integer) where {D}
    r = _check_rank(layout, rank)
    return Tuple(CartesianIndices(layout.ranks)[r])
end

"""
    rank_index(layout, coords) -> Union{Int,Nothing}

Return the 1-based linear rank for 1-based Cartesian `coords`. Periodic axes
wrap. Nonperiodic out-of-range coordinates return `nothing`.
"""
function rank_index(layout::LogicalRankLayout{D}, coords::NTuple{D,<:Integer}) where {D}
    cc = ntuple(d -> _rank_coordinate("coords", coords[d], d), D)
    wrapped = ntuple(d -> begin
        c = cc[d]
        if layout.periodic[d]
            mod1(c, layout.ranks[d])
        elseif 1 <= c <= layout.ranks[d]
            c
        else
            0
        end
    end, D)
    any(==(0), wrapped) && return nothing
    return LinearIndices(layout.ranks)[wrapped...]
end

# Use the same monotone sequence of stored cuts for bounds and migration.
# Widen Float32 before multiplying. If even the widest product could
# overflow, form the bounded fraction first for *all* cuts on this axis.
@inline function _rank_cut(L::T, k::Int, n::Int) where {T}
    k == 0 && return zero(T)
    k == n && return L
    wide = Float64(L)
    cut = isfinite(wide * n) ? (wide * k) / n : wide * (k / n)
    return min(T(cut), L)
end

@inline function _rank_axis_owner(x, L, n)
    lo, hi = 0, n
    # Up to four ranks need at most two comparisons anyway. On longer
    # axes try the arithmetic estimate first, but never trust a rounded
    # product at a cut. The estimate can round to n, even at typemax(Int).
    if n > 4
        scaled = (Float64(x) / Float64(L)) * n
        guess = scaled >= Float64(n) ? n - 1 : floor(Int, scaled)
        if x < _rank_cut(L, guess, n)
            hi = guess
        elseif x >= _rank_cut(L, guess + 1, n)
            lo = guess + 1
        else
            return guess + 1
        end
    end
    while hi - lo > 1
        mid = lo + (hi - lo) ÷ 2
        if x < _rank_cut(L, mid, n)
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

"""
    rank_bounds(g, layout, rank) -> (; lo, hi)

Physical half-open bounds `[lo[d], hi[d])` for `rank` on grid `g`. The last
subdomain on each axis ends exactly at `g.L[d]`.
"""
function rank_bounds(g::FourierGrid{D,T}, layout::LogicalRankLayout{D}, rank::Integer) where {D,T}
    coords = rank_coords(layout, rank)
    lo = ntuple(d -> _rank_cut(g.L[d], coords[d] - 1, layout.ranks[d]), D)
    hi = ntuple(d -> _rank_cut(g.L[d], coords[d], layout.ranks[d]), D)
    return (; lo, hi)
end

"""
    rank_of_position(x, g, layout) -> Union{Int,Nothing}

Destination rank for physical position tuple `x`. Periodic axes are classified
after wrapping into `[0, L)`. Nonperiodic out-of-domain positions return
`nothing`.
"""
function rank_of_position(
    x::NTuple{D,<:Real},
    g::FourierGrid{D,T},
    layout::LogicalRankLayout{D},
) where {D,T}
    coords = ntuple(d -> begin
        xd = T(x[d])
        isfinite(xd) || throw(ArgumentError("x[$d] must be finite"))
        Ld = g.L[d]
        if layout.periodic[d]
            xd = _periodic_coordinate(xd, zero(T), Ld, Ld)
        elseif xd < zero(T) || xd >= Ld
            return 0
        end
        _rank_axis_owner(xd, Ld, layout.ranks[d])
    end, D)
    any(==(0), coords) && return nothing
    return rank_index(layout, coords)
end

function _slab_axis(layout::LogicalRankLayout{D}) where {D}
    axes = findall(>(1), layout.ranks)
    length(axes) <= 1 || throw(
        ArgumentError(
            "slab ghost exchange supports one decomposed axis; got ranks=$(layout.ranks)",
        ),
    )
    return isempty(axes) ? 0 : axes[1]
end

function _face_ranges(A::AbstractArray{T,D}, axis::Integer, r::UnitRange{Int}) where {T,D}
    # The callers describe a face by position in the slab. Use ordinary
    # ranges so each face view has one-based axes independent of its parent.
    lo = firstindex(A, axis)
    face = (lo+(first(r)-1)):(lo+(last(r)-1))
    return ntuple(d -> d == axis ? face : (firstindex(A, d):lastindex(A, d)), D)
end

function _slab_face_ranges(A::AbstractArray, axis::Integer, halo::Integer)
    h = Int(halo)
    nloc = size(A, axis)
    return (;
        lower_ghost = _face_ranges(A, axis, 1:h),
        lower_owned = _face_ranges(A, axis, (h+1):(2h)),
        upper_owned = _face_ranges(A, axis, (nloc-2h+1):(nloc-h)),
        upper_ghost = _face_ranges(A, axis, (nloc-h+1):nloc),
    )
end

_slab_components(A::AbstractArray) = (A,)
_slab_components(arrays::Tuple) = arrays

function _check_slab_aliases(arrays)
    for i in eachindex(arrays), j = 1:(i-1)
        Base.mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("slab components must have disjoint storage"))
    end
end

function _local_slab_layout(ranks, layout, h)
    Base.require_one_based_indexing(ranks)
    length(ranks) == nranks(layout) ||
        throw(ArgumentError("number of slabs must equal nranks(layout)"))
    axis = _slab_axis(layout)
    axis == 0 && return axis
    reference = _slab_components(first(ranks))
    for (r, slab) in pairs(ranks)
        arrays = _slab_components(slab)
        _check_slab_aliases(arrays)
        for (c, A) in pairs(arrays)
            h <= size(A, axis) ÷ 3 ||
                throw(DimensionMismatch("rank $r component $c is too short for halo=$h"))
            for d = 1:ndims(A)
                d == axis && continue
                size(A, d) == size(reference[c], d) ||
                    throw(DimensionMismatch("rank $r component $c has a different face shape"))
            end
            for s = 1:(r-1), B in _slab_components(ranks[s])
                Base.mightalias(A, B) &&
                    throw(ArgumentError("slabs on ranks $s and $r must have disjoint storage"))
            end
        end
    end
    return axis
end

# Read only owned cells for field exchange and only ghosts for moment
# exchange. These regions are disjoint even on the shortest legal slab.
# Keep ghosts until all readers finish, and accumulate the lower neighbor
# first, as in the MPI receive path when both owned faces overlap.
function _local_slabs!(ranks, layout, halo, field, fill_value, clear_ghosts)
    h = _require_positive_intlike("halo", halo)
    axis = _local_slab_layout(ranks, layout, h)
    axis == 0 && return (0, 0)
    # Stage all exterior values before writing any component. A supplied
    # array may need broadcasting or share storage with a boundary slab.
    exterior = if field && !layout.periodic[axis]
        map(_slab_components(first(ranks))) do A
            shape = ntuple(d -> d == axis ? h : size(A, d), ndims(A))
            buffer = Array{eltype(A)}(undef, shape)
            buffer .= fill_value
            buffer
        end
    end
    exchanged = outside = 0
    for (r, slab) in pairs(ranks)
        coords = rank_coords(layout, r)
        for side in (-1, 1)
            neighbor = rank_index(
                layout,
                ntuple(d -> d == axis ? coords[d] + side : coords[d], length(coords)),
            )
            for (c, A) in pairs(_slab_components(slab))
                faces = _slab_face_ranges(A, axis, h)
                ghost = side < 0 ? faces.lower_ghost : faces.upper_ghost
                if neighbor === nothing
                    target = view(A, ghost...)
                    field && copyto!(target, exterior[c])
                    outside += length(target)
                    continue
                end
                B = _slab_components(ranks[neighbor])[c]
                source = _slab_face_ranges(B, axis, h)
                if field
                    owned = side < 0 ? source.upper_owned : source.lower_owned
                    target = view(A, ghost...)
                    copyto!(target, view(B, owned...))
                else
                    owned = side < 0 ? faces.lower_owned : faces.upper_owned
                    ghost = side < 0 ? source.upper_ghost : source.lower_ghost
                    target = view(A, owned...)
                    target .+= view(B, ghost...)
                end
                exchanged += length(target)
            end
        end
    end
    if clear_ghosts
        for slab in ranks, A in _slab_components(slab)
            faces = _slab_face_ranges(A, axis, h)
            fill!(view(A, faces.lower_ghost...), zero(eltype(A)))
            fill!(view(A, faces.upper_ghost...), zero(eltype(A)))
        end
    end
    return (exchanged, outside)
end

"""
    exchange_field_halos!(rank_arrays, layout; halo=1, fill_value=zero(T))

Copy slab field halo values between neighboring logical ranks. `rank_arrays[r]`
is a rank-local field array with `halo` ghost cells on both sides of the single
decomposed axis. Lower ghost cells receive the lower neighbor's upper owned
boundary cells; upper ghost cells receive the upper neighbor's lower owned
boundary cells. Periodic rank layouts wrap through [`rank_index`](@ref).
Nonperiodic exterior ghost cells are filled with `fill_value`. Slabs and tuple
components must have disjoint writable storage. Only the lengths along the
decomposed axis may differ between ranks.

This is a deterministic local reference for MPI field-halo exchange. It does
not implement message passing and deliberately rejects pencil decompositions.
Returns `(; exchanged, filled)`, the number of scalar ghost entries copied from
neighbors or filled at nonperiodic exterior boundaries.
"""
function exchange_field_halos!(
    rank_arrays::AbstractVector{<:AbstractArray{T,D}},
    layout::LogicalRankLayout{D};
    halo::Integer = 1,
    fill_value = zero(T),
) where {T,D}
    exchanged, filled = _local_slabs!(rank_arrays, layout, halo, true, fill_value, false)
    return (; exchanged, filled)
end

function exchange_field_halos!(
    rank_fields::AbstractVector{<:NTuple{N,<:AbstractArray{T,D}}},
    layout::LogicalRankLayout{D};
    halo::Integer = 1,
    fill_value = zero(T),
) where {N,T,D}
    exchanged, filled = _local_slabs!(rank_fields, layout, halo, true, fill_value, false)
    return (; exchanged, filled)
end

"""
    exchange_ghost_moments!(rank_arrays, layout; halo=1, clear_ghosts=true)

Accumulate slab ghost-zone moment contributions into neighboring rank interiors.
`rank_arrays[r]` is a rank-local moment array with `halo` ghost cells on both
sides of the single decomposed axis. Lower ghost cells are added to the lower
neighbor's upper owned boundary cells; upper ghost cells are added to the upper
neighbor's lower owned boundary cells. Periodic rank layouts wrap through
[`rank_index`](@ref); nonperiodic exterior ghost contributions are dropped.
The storage and shape requirements are those of [`exchange_field_halos!`](@ref).

This is a deterministic local reference for MPI ghost-moment exchange. It does
not implement message passing and deliberately rejects pencil decompositions.
Returns `(; exchanged, dropped)`, the number of scalar ghost entries added or
dropped.
"""
function exchange_ghost_moments!(
    rank_arrays::AbstractVector{<:AbstractArray{T,D}},
    layout::LogicalRankLayout{D};
    halo::Integer = 1,
    clear_ghosts::Bool = true,
) where {T,D}
    exchanged, dropped = _local_slabs!(rank_arrays, layout, halo, false, nothing, clear_ghosts)
    return (; exchanged, dropped)
end

function exchange_ghost_moments!(
    rank_moments::AbstractVector{<:NTuple{N,<:AbstractArray{T,D}}},
    layout::LogicalRankLayout{D};
    halo::Integer = 1,
    clear_ghosts::Bool = true,
) where {N,T,D}
    exchanged, dropped = _local_slabs!(rank_moments, layout, halo, false, nothing, clear_ghosts)
    return (; exchanged, dropped)
end

function _diagnostic_reduction_op(op::Symbol)
    op === :sum && return +
    op === :min && return min
    op === :max && return max
    throw(ArgumentError("diagnostic reduction op must be :sum, :min, or :max, got $op"))
end

function _reduce_diagnostic_values(values::AbstractVector, op)
    isempty(values) && throw(ArgumentError("cannot reduce an empty diagnostic collection"))
    first_value = first(values)

    if first_value isa NamedTuple
        key_tuple = keys(first_value)
        for value in values
            value isa NamedTuple && keys(value) == key_tuple ||
                throw(ArgumentError("all diagnostic NamedTuples must have the same keys"))
        end
        reduced = ntuple(
            i -> _reduce_diagnostic_values([getfield(value, key_tuple[i]) for value in values], op),
            length(key_tuple),
        )
        return NamedTuple{key_tuple}(reduced)
    elseif first_value isa Tuple
        n = length(first_value)
        for value in values
            value isa Tuple && length(value) == n ||
                throw(ArgumentError("all diagnostic Tuples must have the same length"))
        end
        return ntuple(i -> _reduce_diagnostic_values([value[i] for value in values], op), n)
    elseif first_value isa AbstractArray
        ax = axes(first_value)
        # A count of true flags need not fit in the input storage, even
        # when the local flags are packed into a BitArray.
        out = if op === (+) && eltype(first_value) === Bool
            copyto!(similar(first_value, Int), first_value)
        else
            copy(first_value)
        end
        for value in Iterators.drop(values, 1)
            value isa AbstractArray ||
                throw(ArgumentError("all diagnostic array leaves must be arrays"))
            axes(value) == ax ||
                throw(DimensionMismatch("diagnostic array axes $(axes(value)) do not match $ax"))
            out .= op.(out, value)
        end
        return out
    elseif first_value isa Number
        for value in values
            value isa Number || throw(ArgumentError("all diagnostic scalar leaves must be numbers"))
        end
        op === (+) && first_value isa Bool && return mapreduce(+, +, values)
        return reduce(op, values)
    else
        throw(ArgumentError("unsupported diagnostic reduction leaf type $(typeof(first_value))"))
    end
end

"""
    reduce_diagnostics(local_values; op=:sum)

Reduce rank-local diagnostic values with deterministic local semantics. Supports
numeric scalars, arrays with identical axes, tuples, and named tuples composed
of those leaves. `op` may be `:sum`, `:min`, or `:max`. Sums of Boolean
leaves produce `Int` counts, including for a single contributor.

This is the serial reference for MPI diagnostic allreduces: an MPI backend can
replace the outer collection with communicator-local values and preserve these
structure and error semantics.
"""
function reduce_diagnostics(local_values::AbstractVector; op::Symbol = :sum)
    return _reduce_diagnostic_values(local_values, _diagnostic_reduction_op(op))
end

sum_diagnostics(local_values::AbstractVector) = reduce_diagnostics(local_values; op = :sum)
min_diagnostics(local_values::AbstractVector) = reduce_diagnostics(local_values; op = :min)
max_diagnostics(local_values::AbstractVector) = reduce_diagnostics(local_values; op = :max)
