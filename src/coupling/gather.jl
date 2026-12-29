# Gather.jl — field gather (from deposit.jl)

function _validate_gather_storage(outputs, fields, ps)
    for (i, out) in enumerate(outputs)
        _require_particle_write_buffer(out, "gather", "output")
        for x in ps.x
            _particle_arrays_mightalias(out, x) &&
                throw(ArgumentError("gather output must not alias particle positions"))
        end
        for field in fields
            _particle_arrays_mightalias(out, field) &&
                throw(ArgumentError("gather output must not alias the grid field"))
        end
        for j = 1:(i-1)
            _particle_arrays_mightalias(out, outputs[j]) &&
                throw(ArgumentError("gather outputs must not overlap"))
        end
    end
    return nothing
end

# Match scatter's multiplication order when a tensor weight loses range.
# Multiplying a large field by the separate factors can give a normal term
# even if the product of the weights alone rounds to zero.
@inline function _gather_product(value, w::T, st, o, ops) where {T}
    if T <: _IEEEFloat && length(st) > 1 && w < floatmin(T)
        factors = ntuple(d -> st[d][2][o[d]], length(st))
        return _moment_stencil_value(value, factors, ops)
    end
    return _scalar_mul(ops, value, w)
end

"""
    gather_scalar!(out, field, ps, g, shape)

Interpolate `out[p] = Σ_g field_g · S_g(x_p)` — the transpose of
[`deposit_scalar!`](@ref) with the same shape. The output must be writable
and independent of the grid field and particle positions.
"""
function gather_scalar!(
    out::AbstractVector{T},
    field::Array{T,D},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
) where {D,T}
    length(out) == nparticles(ps) || throw(DimensionMismatch("out length ≠ particle count"))
    size(field) == g.n ||
        throw(DimensionMismatch("field size $(size(field)) does not match grid size $(g.n)"))
    _validate_particle_positions(ps)
    _validate_gather_storage((out,), (field,), ps)
    n = g.n
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    @inbounds for (p, oi) in enumerate(eachindex(out))
        st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
        acc = zero(T)
        for c in stamp
            o = Tuple(c)
            w = one(T)
            for d = 1:D
                w *= st[d][2][o[d]]
            end
            idx = ntuple(d -> _wrapped_cell(st[d][1] + o[d] - 1, n[d]), D)
            acc += _gather_product(field[idx...], w, st, o, _DefaultScalarOps())
        end
        out[oi] = acc
    end
    return out
end

# One canonical vector gather row; distributed ownership supplies only the lookup.
@inline function _gather_vector_stencil(
    field_at,
    st,
    n,
    stamp,
    ::Type{T},
    boundary = Val(:periodic),
    complete = Val(false),
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    complete isa Val{true} &&
        return _gather_vector_stencil_exact(field_at, st, n, stamp, T, boundary)
    ax = ay = az = zero(T)
    rx = ry = rz = false
    for c in stamp
        o = Tuple(c)
        w = one(T)
        for d = 1:length(n)
            w = _scalar_mul(ops, w, st[d][2][o[d]])
        end
        idx = _stencil_node_index(st, n, o, boundary)
        values = field_at(idx)
        x = _gather_product(values[1], w, st, o, ops)
        y = _gather_product(values[2], w, st, o, ops)
        z = _gather_product(values[3], w, st, o, ops)
        ax = _scalar_add(ops, ax, x)
        ay = _scalar_add(ops, ay, y)
        az = _scalar_add(ops, az, z)
        # Every term of a uniform field can round to zero. A large
        # charge-to-mass ratio can still resolve the complete kick.
        if complete isa Union{Val{:implicit},Val{:loss_flags}} &&
           (!iszero(w) || all(d -> !iszero(st[d][2][o[d]]), 1:length(n)))
            if complete isa Val{:loss_flags}
                # A zero tensor weight can still have nonzero factors.
                # Check the product after the wide-field retry above.
                rx |= !iszero(values[1]) & iszero(x)
                ry |= !iszero(values[2]) & iszero(y)
                rz |= !iszero(values[3]) & iszero(z)
            else
                rx |= !iszero(values[1]) & (abs(x) < floatmin(T))
                ry |= !iszero(values[2]) & (abs(y) < floatmin(T))
                rz |= !iszero(values[3]) & (abs(z) < floatmin(T))
            end
        end
    end
    complete isa Val{:loss_flags} && return (ax, ay, az), (rx, ry, rz)
    if complete isa Val{:implicit}
        # N individually rounded subnormal products can lose up to N
        # half quanta. Keep the native result once its spacing covers
        # that scale, even for a cubic tail close to a periodic knot.
        floor = T(length(stamp)) * floatmin(T)
        rx = !isfinite(ax) | (rx & (abs(ax) < floor))
        ry = !isfinite(ay) | (ry & (abs(ay) < floor))
        rz = !isfinite(az) | (rz & (abs(az) < floor))
        if rx | ry | rz
            # The coupled trial checks representability after routing.
            exact = _gather_vector_stencil_exact(field_at, st, n, stamp, T, boundary, false)
            return rx ? exact[1] : ax, ry ? exact[2] : ay, rz ? exact[3] : az
        end
    end
    return ax, ay, az
end

# The exact gather from double-double sums, with whether each component is
# certainly rounded once from the exact sum. With N nodes, all neglected roundings
# stay below (N + 8)² * 2^-106 times the sum of term magnitudes while products
# are far from the ends of the range. `bound` is four times that.
@inline function _gather_vector_stencil_certified(
    field_at,
    st::NTuple{D,Any},
    n,
    stamp,
    ::Type{T},
    boundary,
) where {D,T<:Union{Float32,Float64}}
    head = tail = size = largest = (0.0, 0.0, 0.0)
    _boris_accuracy_mode() || return (zero(T), zero(T), zero(T)), false
    for c in stamp
        o = Tuple(c)
        weight = (Float64(st[1][2][o[1]]), 0.0)
        for d = 2:D
            product, rest = _eft_two_product(weight[1], Float64(st[d][2][o[d]]))
            weight = (product, fma(weight[2], Float64(st[d][2][o[d]]), rest))
        end
        values = map(Float64, field_at(_stencil_node_index(st, n, o, boundary)))
        terms = map(values, (weight, weight, weight)) do value, w
            product, rest = _eft_two_product(w[1], value)
            return product, fma(w[2], value, rest)
        end
        sums = map((a, term) -> _eft_two_sum(a, term[1]), head, terms)
        head = map(first, sums)
        tail = map((a, s, term) -> a + (s[2] + term[2]), tail, sums, terms)
        size = map((a, term) -> a + abs(term[1]), size, terms)
        largest = map((a, value) -> max(a, abs(value)), largest, values)
    end
    factor = 4 * Float64(length(stamp) + 8)^2 * 0x1p-106
    out = map(head, tail, size, largest) do a, b, magnitude, field
        iszero(field) && return zero(T), true
        0x1p-400 <= magnitude <= 0x1p500 && field <= 0x1p500 || return zero(T), false
        value, rest = _eft_two_sum(a, b)
        bound = factor * magnitude
        return _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
    end
    return map(first, out), all(last, out)
end

# Rounding to nearest is monotone, so a value between two numbers that round
# alike rounds like them. `lower` and `upper` are themselves rounded: at Float64
# they can only equal `value`, and at Float32 their neighbors are tested.
@inline _certain_rounding(::Type{Float64}, value, lower, upper) =
    value, lower == value == upper && !iszero(value)
@inline function _certain_rounding(::Type{Float32}, value, lower, upper)
    a, b = Float32(prevfloat(lower)), Float32(nextfloat(upper))
    return a, a == b && !iszero(a) && isfinite(a)
end

# Round a double-double once from its exact value, with whether that is certain. A few
# double-double operations on `_dd_factor` operands lose less than 2^-96 of the value.
@inline function _certain_dd(::Type{T}, (value, rest)::_DoubleFloat64) where {T}
    bound = 0x1p-96 * abs(value)
    return _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
end

# Complete the same stored per-axis stencil, with one publication per component.
# The stored weights and fields are binary, so the sums need no common divisors.
function _gather_vector_stencil_exact(
    field_at,
    st::NTuple{D,Any},
    n,
    stamp,
    ::Type{T},
    boundary,
    require_finite = true,
) where {D,T<:_IEEEFloat}
    if T !== Float16
        certified, resolved = _gather_vector_stencil_certified(field_at, st, n, stamp, T, boundary)
        resolved && return certified
    end
    weights = map(axis -> map(_dyadic_parts, axis[2]), st)
    sums = (_DyadicSum(), _DyadicSum(), _DyadicSum())
    term = BigInt()
    for c in stamp
        o = Tuple(c)
        values = field_at(_stencil_node_index(st, n, o, boundary))
        for k = 1:3
            integer, power = _dyadic_parts(values[k])
            _set_int64!(term, integer)
            for d = 1:D
                weight, exponent = weights[d][o[d]]
                _mul_int64!(term, term, weight)
                power += exponent
            end
            _dyadic_add!(sums[k], term, power)
        end
    end
    out = map(x -> _from_exact(T, _exact_rational(x)), sums)
    !require_finite ||
        all(isfinite, out) ||
        throw(ArgumentError("complete vector gather exceeds its materialized field range"))
    return out
end

"""
Gather a 3-component grid field to particles using a shared interpolation
stencil. Outputs must be writable and disjoint from each other, all grid
fields and particle positions.
"""
function gather_vector!(
    out::NTuple{3,<:AbstractVector{T}},
    field::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
) where {D,T}
    return _gather_vector!(out, field, ps, g, shape, Val(false))
end

function _gather_vector!(
    out::NTuple{3,<:AbstractVector{T}},
    field::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    complete::Union{Val{false},Val{true},Val{:implicit}},
) where {D,T}
    for c = 1:3
        length(out[c]) == nparticles(ps) ||
            throw(DimensionMismatch("out[$c] length ≠ particle count"))
        size(field[c]) == g.n || throw(
            DimensionMismatch("field[$c] size $(size(field[c])) does not match grid size $(g.n)"),
        )
    end
    _validate_particle_positions(ps)
    _validate_gather_storage(out, field, ps)
    n = g.n
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    output_indices = zip(eachindex(out[1]), eachindex(out[2]), eachindex(out[3]))
    @inbounds for (p, oi) in enumerate(output_indices)
        st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
        ax, ay, az = _gather_vector_stencil(st, n, stamp, T, Val(:periodic), complete) do idx
            (field[1][idx...], field[2][idx...], field[3][idx...])
        end
        out[1][oi[1]] = ax
        out[2][oi[2]] = ay
        out[3][oi[3]] = az
    end
    return out
end

"Number density n_g = (Σ_p w_p S_g)/ΔV."
