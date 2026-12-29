# Standalone periodic coupling on the task's current stream. Resident
# steppers use their own bound stream and narrower primary-box chart.
const _CCGrid{T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}

function _cc_layout(ps::_CXParticle{D,T}, g, shape) where {D,T}
    1 <= D <= 3 && shape isa Union{_CH.NGP,_CH.CIC,_CH.TSC,_CH.PCS} ||
        throw(ArgumentError("CUDA coupling requires D1–3 and NGP, CIC, TSC or PCS"))
    all(k -> 1 <= k <= min(maxintfloat(T), _CH_INDEX_LIMIT), g.n) &&
        prod(big.(g.n)) <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA coupling grid exceeds the chart index range"))
    all(x -> isfinite(x) && x >= floatmin(T), (g.L..., g.dx...)) ||
        throw(ArgumentError("CUDA coupling requires positive normal periods and cell widths"))
    count = _CH._check_particle_storage_axes(ps)
    ctx, dev = CUDA.context(), CUDA.device()
    _cx_check_particles(ps, (ps.q, ps.m), ctx, dev)
    return (; ctx, dev, count, stream = CUDA.stream())
end

# Dense CuArrays can wrap overlapping memory even with different owners.
# Read-only arguments may be repeated, including a repeated vector field.
function _cc_disjoint(outputs, inputs)
    for (i, out) in pairs(outputs)
        a, na = _ch_span(out)
        for other in (inputs..., outputs[1:i-1]...)
            b, nb = _ch_span(other)
            if _ch_alias(out, other) || (na > 0 && nb > 0 && (a <= b ? b - a < na : a - b < nb))
                throw(ArgumentError("CUDA coupling output overlaps an input or another output"))
            end
        end
    end
end

# Use a floating remainder before scaling. x/dx may overflow or lose
# every cell bit even though the coordinate in the primary box is small.
@inline function _cc_stencil(status, x::NTuple{D}, p, L, dx, n, shape) where {D}
    return ntuple(Val(D)) do d
        value = @inbounds x[d][p]
        if !isfinite(value)
            _ch_flag!(status, 1, p, d)
            value = zero(value)
        end
        if value < 0 || value >= L[d]
            value = rem(value, L[d])
            if value < 0
                if shape isa _CH.NGP
                    # Compare L + rem(x,L) with (a + 1/2)dx before the
                    # low part is rounded away. The threshold -tail is
                    # representable, so downward rounding makes this exact.
                    primary, tail = _cx_two_sum(Float64(L[d]), Float64(value))
                    h = Float64(dx[d])
                    a = floor(CUDA.div_rn(primary, h))
                    up = CUDA.fma_rm(-(a + 0.5), h, primary) >= -tail
                    return unsafe_trunc(Int, a) + Int(up), (1.0,)
                end
                # Adding a short negative image to L can create an NGP
                # tie or erase an entire spline tail. Measure it from
                # node n instead, including the rounding in the width.
                primary, tail = _cx_two_sum(L[d], value)
                if iszero(tail)
                    value = primary
                else
                    origin = fma(-oftype(value, n[d]), dx[d], L[d])
                    value = CUDA.add_rn(value, origin)
                end
            end
        end
        s = CUDA.div_rn(value, dx[d])
        # A short displacement on either side of the seam can disappear
        # before multiplication by a large source or field restores it.
        if shape isa _CH.CIC && _ch_zero(s) && !_ch_zero(value)
            _ch_flag!(status, 3, p, d)
        end
        if shape isa _CH.PCS
            # No standalone deposit can collect more than 2^31 rows
            # and 4^3 images per row. Below these distances even that
            # many maximum inputs give less than half a subnormal.
            cutoff = s isa Float32 ? 2.0f0^-106 : 0x1p-713
            if abs(s) < cutoff
                s < 0 && return _cx_reflected_weights(shape, zero(s), n[d])
                s = zero(s)
            elseif s isa Float64 && _cx_pcs_unresolved(s)
                _ch_flag!(status, 3, p, d)
            end
        end
        if -n[d] <= s < 0
            base, weights = _cx_reflected_weights(shape, -s, n[d])
            return base, map(Float64, weights)
        end
        if !(isfinite(s) && 0 <= s <= n[d] + 1)
            _ch_flag!(status, 3, p, d)
            s = zero(s)
        end
        a = floor(s)
        shape isa _CH.NGP && return _cx_ngp_node(value, dx[d], s, a), (1.0,)
        base, weights = _cx_weights(shape, s, unsafe_trunc(Int, a), CUDA.sub_rn(s, a))
        return base, map(Float64, weights)
    end
end

@inline function _cc_contribution(status, p, value, factors)
    w = Float64(value)
    isfinite(w) || _ch_flag!(status, 3, p, 0)
    any(iszero, factors) && return 0.0
    for a in factors
        term = CUDA.mul_rn(w, a)
        isfinite(term) && (iszero(w) || iszero(a) || !iszero(term)) || _ch_flag!(status, 5, p, 0)
        w = term
    end
    return w
end

@inline function _cc_store!(status, out, i, x, c)
    value = eltype(out)(x)
    isfinite(value) && (iszero(x) || !iszero(value)) || _ch_flag!(status, 5, i, c)
    @inbounds out[i] = value
    return nothing
end

# Each particle visits the same periodic images with the same sequence
# of products in either direction, including repeated nodes on short axes.
function _cc_couple!(
    status,
    out,
    values,
    x::NTuple{D},
    L,
    dx,
    n,
    shape,
    ::Val{K},
    count,
) where {D,K}
    p = _ch_index()
    if p <= count
        st = _cc_stencil(status, x, p, L, dx, n, shape)
        stamp = CartesianIndices(ntuple(d -> length(st[d][2]), Val(D)))
        result = ntuple(_ -> 0.0, Val(K))
        @inbounds for cell in stamp
            o = Tuple(cell)
            factors = ntuple(d -> st[d][2][o[d]], Val(D))
            idx = _CH._stencil_node_index(st, n, o, Val(:periodic))
            node = LinearIndices(n)[idx...]
            if K == 0
                term = _cc_contribution(status, p, values[p], factors)
                CUDA.atomic_add!(pointer(out, node), term)
            else
                result = map(result, values) do current, field
                    CUDA.add_rn(current, _cc_contribution(status, p, field[node], factors))
                end
            end
        end
        if K != 0
            @inbounds for c = 1:K
                _cc_store!(status, out[c], p, result[c], c)
            end
        end
    end
    return nothing
end

function _cc_cast!(status, candidate, raw, count)
    i = _ch_index()
    if i <= count
        @inbounds _cc_store!(status, candidate, i, raw[i], 1)
    end
    return nothing
end

function _cc_stage(layout)
    status = _CHStatus(undef, 3)
    fill!(status, Int64(0))
    return (; status, layout.stream)
end

function _CH.deposit_scalar!(
    out::_CCGrid{T,D},
    ps::_CXParticle{D,T},
    vals::_CXVector{T},
    g::_CH.FourierGrid{D,T},
    shape::_CH.ShapeFunction,
) where {D,T<:_CXReal}
    a = _cc_layout(ps, g, shape)
    _cx_check_array(out, g.n, a.ctx, a.dev)
    _ch_vector_binding(vals, a.count, a.ctx, a.dev)
    _cc_disjoint((out,), (_cx_binding(ps)..., vals))
    st = _cc_stage(a)
    raw = _cx_array(Float64, g.n)
    fill!(raw, 0.0)
    _ch_enqueue!(
        st,
        "standalone deposit",
        _cc_couple!,
        a.count,
        raw,
        vals,
        ps.x,
        g.L,
        g.dx,
        g.n,
        shape,
        Val(0),
    )
    candidate = T === Float64 ? raw : similar(out)
    _ch_enqueue!(st, "standalone density range", _cc_cast!, length(out), candidate, raw)
    _ch_status!(st.status, st.stream, "standalone deposit")
    copyto!(out, candidate)
    CUDA.synchronize(st.stream)
    return out
end

function _cc_gather(outputs::NTuple{K}, fields, ps, g, shape) where {K}
    a = _cc_layout(ps, g, shape)
    for out in outputs
        _ch_vector_binding(out, a.count, a.ctx, a.dev)
    end
    for field in fields
        _cx_check_array(field, g.n, a.ctx, a.dev)
    end
    _cc_disjoint(outputs, (ps.x..., fields...))
    iszero(a.count) && return outputs
    st = _cc_stage(a)
    candidate = map(similar, outputs)
    _ch_enqueue!(
        st,
        "standalone gather",
        _cc_couple!,
        a.count,
        candidate,
        fields,
        ps.x,
        g.L,
        g.dx,
        g.n,
        shape,
        Val(K),
    )
    _ch_status!(st.status, st.stream, "standalone gather")
    foreach(copyto!, outputs, candidate)
    CUDA.synchronize(st.stream)
    return outputs
end

function _CH.gather_scalar!(
    out::_CXVector{T},
    field::_CCGrid{T,D},
    ps::_CXParticle{D,T},
    g::_CH.FourierGrid{D,T},
    shape::_CH.ShapeFunction,
) where {D,T<:_CXReal}
    return only(_cc_gather((out,), (field,), ps, g, shape))
end

function _CH.gather_vector!(
    out::NTuple{3,_CXVector{T}},
    field::NTuple{3,_CCGrid{T,D}},
    ps::_CXParticle{D,T},
    g::_CH.FourierGrid{D,T},
    shape::_CH.ShapeFunction,
) where {D,T<:_CXReal}
    return _cc_gather(out, field, ps, g, shape)
end
