# A read-only pass checks the whole batch. The publication kernel reads
# the completed status on the same stream and repeats the local arithmetic
# only on success. No particle-sized staging or host copy is required.
function _cm_run!(ps, outputs, inputs, label, kernel::F, args...) where {F}
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA motion requires nearest rounding and gradual underflow"))
    n = _CH._check_particle_storage_axes(ps)
    ctx, dev = CUDA.context(), CUDA.device()
    _cx_check_particles(ps, (ps.q, ps.m), ctx, dev)
    for v in (inputs..., outputs...)
        _ch_vector_binding(v, n, ctx, dev)
    end
    _cc_disjoint(outputs, inputs)
    n == 0 && return ps
    st = _cc_stage((; stream = CUDA.stream()))
    _ch_enqueue!(st, label, kernel, n, Val(false), args...)
    _ch_enqueue!(st, label, kernel, n, Val(true), args...)
    _ch_status!(st.status, st.stream, label)
    return ps
end

@inline _cm_read(field::NTuple{3,T}, p) where {T<:_CXReal} = field
@inline _cm_read(field, p) = map(a -> @inbounds(a[p]), field)

function _cm_boris!(status, ::Val{write}, x, v, mid, E, B, qm, dt, n) where {write}
    p = _ch_index()
    p > n && return nothing
    @inbounds begin
        write && !iszero(status[1]) && return nothing
        opening = _cm_read(v, p)
        electric, magnetic = _cm_read(E, p), _cm_read(B, p)
        value, parts =
            _CH._boris_kick_parts(opening..., electric..., magnetic..., qm, dt, _CUDARNOps())
        if !write
            all(_ch_supported, (opening..., electric..., magnetic...)) || _ch_flag!(status, 1, p, 1)
            # If every scale used by the range guard vanished, check
            # whether a nonzero kick underflowed on a stationary ion.
            lost =
                !iszero(qm) &&
                !iszero(dt) &&
                !all(iszero, electric) &&
                all(iszero, opening) &&
                iszero(parts[2]) &&
                iszero(parts[3]) &&
                iszero(parts[4])
            if lost ||
               !_CH._boris_kick_in_range(value, parts, opening..., qm, dt) ||
               !all(_ch_supported, value)
                _ch_flag!(status, 4, p, 1)
            end
        end
        for d in eachindex(x)
            a = x[d][p]
            # A fused multiply-add rounds the complete drift, including
            # cases where the displacement alone would overflow.
            b = fma(value[d], dt, a)
            if mid !== nothing
                c = fma(value[d], CUDA.mul_rn(dt, oftype(dt, 0.5)), a)
                if write
                    mid[d][p] = c
                elseif !_ch_supported(c) ||
                       (iszero(c) && iszero(a) && !iszero(dt) && !iszero(value[d]))
                    _ch_flag!(status, 4, p, 6 + d)
                end
            end
            if write
                x[d][p] = b
            elseif !_ch_supported(a) ||
                   !_ch_supported(b) ||
                   (iszero(b) && iszero(a) && !iszero(dt) && !iszero(value[d]))
                _ch_flag!(status, 4, p, 3 + d)
            end
        end
        if write
            for d = 1:3
                v[d][p] = value[d]
            end
        end
    end
    return nothing
end

function _cm_push!(ps::_CXParticle{D,T}, e, b, dt, mid, fields, label) where {D,T<:_CXReal}
    qm = _CH._validated_native_boris_qm(ps)
    h = _CH._validated_boris_dt(label, dt, T)
    z = ntuple(_ -> zero(T), 3)
    _CH._require_native_uniform_boris(qm, h, isempty(fields) ? e : z, isempty(fields) ? b : z)
    outputs = mid === nothing ? (ps.x..., ps.v...) : (ps.x..., ps.v..., mid...)
    inputs = (ps.weight, ps.id, ps.tag, fields...)
    return _cm_run!(ps, outputs, inputs, label, _cm_boris!, ps.x, ps.v, mid, e, b, qm, h)
end

@inline function _cm_uniform_field(name, field::NTuple{3}, ::Type{T}) where {T<:_CXReal}
    values = _CH._validated_uniform_field(name, field, T)
    for i = 1:3
        value = values[i]
        _ch_supported(value) && (!iszero(value) || _CH._particle_stored_zero(field[i])) ||
            throw(ArgumentError("CUDA $name[$i] must be zero or remain normal in $T"))
    end
    return values
end

function _CH.push_uniform!(
    ps::_CXParticle{D,T},
    E::NTuple{3},
    B::NTuple{3},
    dt::Real,
) where {D,T<:_CXReal}
    e = _cm_uniform_field("E", E, T)
    b = _cm_uniform_field("B", B, T)
    return _cm_push!(ps, e, b, dt, nothing, (), "push_uniform!")
end

function _CH.push_gathered!(
    ps::_CXParticle{D,T},
    E::Tuple{<:AbstractVector,<:AbstractVector,<:AbstractVector},
    B::Tuple{<:AbstractVector,<:AbstractVector,<:AbstractVector},
    dt::Real;
    xmid = nothing,
) where {D,T<:_CXReal}
    E isa NTuple{3,_CXVector{T}} && B isa NTuple{3,_CXVector{T}} ||
        throw(ArgumentError("CUDA gathered fields require dense DeviceMemory vectors of $T"))
    if xmid !== nothing
        length(xmid) == D || throw(DimensionMismatch("CUDA midpoint must have $D components"))
        xmid isa NTuple{D,_CXVector{T}} ||
            throw(ArgumentError("CUDA midpoint requires a tuple of DeviceMemory vectors of $T"))
    end
    return _cm_push!(ps, E, B, dt, xmid, (E..., B...), "push_gathered!")
end

# For boxes lying to one side of zero, reflect if needed and write the
# nonnegative lower endpoint as q*width + offset. q fits the mantissa
# because the two stored endpoints are distinct. Correct a rounded-up
# floating quotient before the device uses it to reconstruct the image.
function _cm_chart(lo::T, hi::T) where {T}
    width, tail = _CH._eft_two_sum(hi, -lo)
    isfinite(width) && width >= floatmin(T) && iszero(tail) ||
        throw(ArgumentError("CUDA wrapping needs an exactly represented normal width"))
    start = max(lo, -hi, zero(T))
    q = floor(start / width)
    fma(-q, width, start) < 0 && (q -= one(T))
    offset = fma(-q, width, start)
    0 <= offset < width && q <= maxintfloat(T) ||
        throw(ArgumentError("CUDA periodic origin cannot be resolved"))
    return (lo, hi, width, q, offset)
end

@inline function _cm_image(x, chart)
    lo, hi, width, q, offset = chart
    lo <= x < hi && return x
    x == hi && return lo
    if lo <= 0 <= hi
        r = rem(x, width)
        y = r < lo ? CUDA.add_rn(r, width) : r >= hi ? CUDA.sub_rn(r, width) : r
    else
        # Reduce before translating. Even for floatmax and a tiny
        # offset, subtracting the origin never loses any period bits.
        r = rem(hi < 0 ? -x : x, width)
        shift = zero(x)
        if r < offset
            shift = one(x)
            if r < 0
                s, t = _cx_two_sum(r, width)
                (s < offset || (s == offset && t < 0)) && (shift += one(x))
            end
        end
        multiplier, tail = _cx_two_sum(q, shift)
        iszero(tail) || return oftype(x, NaN)
        y = fma(multiplier, width, r)
        hi < 0 && (y = -y)
    end
    return y == hi ? lo : y
end

function _cm_periodic!(status, ::Val{write}, x, charts, n) where {write}
    p = _ch_index()
    p > n && return nothing
    @inbounds begin
        write && !iszero(status[1]) && return nothing
        for d in eachindex(x)
            a = x[d][p]
            y = _cm_image(a, charts[d])
            if write
                x[d][p] = y
            elseif !isfinite(a) || !(charts[d][1] <= y < charts[d][2])
                _ch_flag!(status, 1, p, d)
            end
        end
    end
    return nothing
end

function _CH.apply_periodic!(
    ps::_CXParticle{D,T},
    lo::NTuple{D},
    hi::NTuple{D},
) where {D,T<:_CXReal}
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA wrapping requires nearest rounding and gradual underflow"))
    low, high = _CH._validated_open_interval(lo, hi, T)
    charts = map(_cm_chart, low, high)
    inputs = (ps.v..., ps.weight, ps.id, ps.tag)
    return _cm_run!(ps, ps.x, inputs, "apply_periodic!", _cm_periodic!, ps.x, charts)
end
