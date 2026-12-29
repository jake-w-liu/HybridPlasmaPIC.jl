# Public Float32 coordinates remain the inputs to both deposit and gather.
# Keep the rounding remainder for the next drift only. Match a row by its
# slot, marker id and coordinates so edits cannot inherit a different orbit.
struct _ESPICDriftPoint{D}
    id::UInt64
    x::NTuple{D,Float32}
    offset::NTuple{D,Float64}
end

mutable struct _ESPICCoordinates{D}
    accepted::Vector{Vector{_ESPICDriftPoint{D}}}
    proposed::Vector{Vector{_ESPICDriftPoint{D}}}
end

function _espic_coordinates(::Val{D}, T, policy) where {D}
    policy === nothing && return nothing
    T === Float32 && policy === :compensated ||
        throw(ArgumentError("particle_coordinates requires :compensated on a Float32 grid"))
    return _ESPICCoordinates{D}(Vector{_ESPICDriftPoint{D}}[], Vector{_ESPICDriftPoint{D}}[])
end

function _espic_validate_coordinates(history, species, staged, buffers)
    history === nothing && return nothing
    _boris_accuracy_mode() ||
        throw(ArgumentError("compensated drifts require nearest rounding and gradual underflow"))
    saved, trial = history.accepted, history.proposed
    _particle_arrays_mightalias(saved, trial) &&
        throw(ArgumentError("electrostatic drift buffers must be independent"))
    for rows in (saved, trial), (i, row) in enumerate(rows)
        alias(a) = _particle_arrays_mightalias(row, a)
        overlaps(ps) = _mightalias_particle_storage(row, ps)
        if any(alias, buffers) ||
           any(overlaps, species) ||
           any(overlaps, staged) ||
           any(j -> alias(rows[j]), 1:i-1) ||
           (rows === trial && any(alias, saved))
            throw(ArgumentError("electrostatic drift buffers must be independent"))
        end
    end
    return nothing
end

@inline function _espic_offset(history::_ESPICCoordinates{D}, i, ps, p) where {D}
    if i <= length(history.accepted) && p <= length(history.accepted[i])
        saved = history.accepted[i][p]
        if saved.id == ps.id[p] && saved.x == map(x -> x[p], ps.x)
            return saved.offset
        end
    end
    return ntuple(_ -> 0.0, Val(D))
end

# A field refresh may follow particle edits. Forget removed rows and anchor
# replaced ones at zero even if another refresh later undoes the edit.
function _espic_refresh_coordinates!(history, species)
    history === nothing && return nothing
    for (i, rows) in enumerate(history.accepted)
        ps = species[i]
        resize!(rows, min(length(rows), nparticles(ps)))
        for p in eachindex(rows)
            δ = _espic_offset(history, i, ps, p)
            rows[p] = _ESPICDriftPoint(ps.id[p], map(x -> x[p], ps.x), δ)
        end
    end
    return nothing
end

# Compare the stored remainder to the spacing on its own side. Adding
# the two words in Float64 can round a damaged offset back onto a tie.
@inline function _espic_drift_cell(x::Float32, δ, L::Float32)
    origin = iszero(x) && δ < 0 ? L : x
    neighbor = δ < 0 ? prevfloat(origin) : nextfloat(origin)
    gap = abs(Float64(neighbor) - Float64(origin))
    return gap, iseven(reinterpret(UInt32, origin))
end

@inline function _espic_drift_inside(x, δ, L)
    gap, even = _espic_drift_cell(x, δ, L)
    return 2abs(δ) < gap || (2abs(δ) == gap && even)
end

# A Float32 product fits exactly in Float64. Reduce long flights *before*
# adding the starting position, and center each term by exact subtraction.
# The two sums retain motion smaller than one Float64 ulp of the position.
@inline function _espic_center(x, L)
    abs(x) >= L && (x = rem(x, L))
    return abs(x) > L / 2 ? x - copysign(L, x) : x
end

@inline function _espic_compensated_drift(x, offset, v, dt, L)
    width = Float64(L)
    move = _espic_center(Float64(v) * Float64(dt), width)
    a, e = _eft_two_sum(_espic_center(Float64(x), width), move)
    b, f = _eft_two_sum(_espic_center(a, width), offset)
    y, low = _eft_two_sum(b, e + f)
    if y < 0
        a, e = _eft_two_sum(width, y)
        y, low = _eft_two_sum(a, e + low)
    end
    rounded = Float32(y)
    high = y - Float64(rounded)
    # At a Float32 midpoint the low part decides the direction. If the
    # new tail itself rounds to the tie, keep it one Float64 ulp inside
    # the chosen interval so the stored pair still rounds to that marker.
    δ = high + low
    if !iszero(low) && signbit(high) == signbit(low)
        other = high > 0 ? nextfloat(rounded) : prevfloat(rounded)
        if Float64(other) - Float64(rounded) == 2high
            rounded = other
            δ = low - high
            δ == -high && (δ = copysign(prevfloat(abs(δ)), δ))
        end
    end
    # A position just below the seam rounds to L and is published as zero.
    # Subtract L in this case so its negative remainder survives the wrap.
    return rounded == L ? 0.0f0 : rounded, δ
end

function _espic_stage_coordinates!(history::_ESPICCoordinates{D}, i, ps, stage, dt, L) where {D}
    rows = history.proposed
    length(rows) < i && push!(rows, _ESPICDriftPoint{D}[])
    row = resize!(rows[i], nparticles(stage))
    for p in eachindex(row)
        previous = _espic_offset(history, i, ps, p)
        offset = ntuple(Val(D)) do d
            x, δ = _espic_compensated_drift(ps.x[d][p], previous[d], stage.v[d][p], dt, L[d])
            stage.x[d][p] = x
            return δ
        end
        row[p] = _ESPICDriftPoint(stage.id[p], map(x -> x[p], stage.x), offset)
    end
    return nothing
end
