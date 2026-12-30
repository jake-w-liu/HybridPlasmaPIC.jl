# Tensor-product particle coupling. Use the same chart for scatter and gather,
# including ties at half nodes and multiple visits on a two-cell periodic axis.
@inline _ch_bits(x::Float32) = reinterpret(UInt32, x) & 0x7fffffff
@inline _ch_zero(x::Float32) = _ch_bits(x) == 0
@inline _ch_supported(x::Float32) = _ch_bits(x) == 0 || 0x00800000 <= _ch_bits(x) < 0x7f800000

# Native NGP checkpoints written before physical midpoint comparisons
# carry no chart tag. Preserve their arithmetic through replay and continuation.
struct _CXKernelNGP
    rounded::Bool
end
_cx_native_ngp(st) = st.shape isa _CH.NGP && !_cx_compensated(st.configuration)
_cx_kernel_shape(st) = _cx_native_ngp(st) ? _CXKernelNGP(st.rounded_ngp) : st.shape
_cx_ngp_configuration(st, c, rounded = st.rounded_ngp) =
    _cx_native_ngp(st) && !rounded ? (; c..., ngp = :physical_midpoint) : c

function _cx_saved_ngp(st, s)
    s isa NamedTuple && haskey(s, :configuration) && s.configuration isa NamedTuple ||
        throw(ArgumentError("missing CUDA Cartesian checkpoint configuration"))
    # The transport schemas were introduced after the chart tag.
    return _cx_native_ngp(st) && !_cx_transport(st.configuration) && !haskey(s.configuration, :ngp)
end

# The stepper is locked. Publish a new policy only after all checks have passed.
function _cx_ngp_scope(f, st, rounded)
    previous = st.rounded_ngp
    st.rounded_ngp = rounded
    try
        return f()
    finally
        st.rounded_ngp = previous
    end
end

# RN division can turn a position just below a midpoint into an
# apparent tie. Compare in physical units. Rounding downward retains
# the sign even for a negative gap smaller than one subnormal.
@inline function _cx_ngp_node(x, dx, s, a, rounded = false)
    r = CUDA.sub_rn(s, a)
    up = if !rounded && r == oftype(r, 0.5)
        CUDA.fma_rm(-(Float64(a) + 0.5), Float64(dx), Float64(x)) >= 0.0
    else
        r >= oftype(r, 0.5)
    end
    return unsafe_trunc(Int, a) + Int(up)
end

@inline _cx_weights(::_CH.NGP, s, a, r) = (a + Int(r >= oftype(r, 0.5)), (one(s),))
@inline _cx_weights(::_CH.CIC, s, a, r) = (a, _CH._cic_weights(s, a, _CUDARNOps()))
@inline function _cx_weights(::_CH.TSC, s, a, r)
    half = oftype(r, 0.5)
    center = a + Int(r > half || (r == half && isodd(a)))
    return (center - 1, _CH._tsc_weights(s, center, _CUDARNOps()))
end
@inline function _cx_weights(::_CH.PCS, s::T, a, r) where {T}
    l = CUDA.sub_rn(one(T), r)
    w = (l^3 / T(6), _CH._pcs_inner(r), _CH._pcs_inner(l), r^3 / T(6))
    # Only the right tail can lose exponent range. A positive left
    # distance is at least eps(T)/2. Preserve ordinary rounded weights.
    if T === Float32
        # Exact grid knots are common. Only a nonzero displacement
        # needs another cube in the wide format.
        tail = r > 0 && w[4] < floatmin(T) ? Float64(r)^3 / 6 : Float64(w[4])
        return a - 1, (Float64(w[1]), Float64(w[2]), Float64(w[3]), tail)
    end
    return a - 1, w
end

@inline _cx_cell_distance(x, p, dx, n) = @inbounds x[p]
@inline _cx_cell_coordinate(x, p, dx, n) = CUDA.div_rn(_cx_cell_distance(x, p, dx, n), dx)

# Center a negative seam remainder on node n before adding it to the
# position. Adding it to the full width can erase a finite CIC or PCS
# contribution even in Float64. Retain any difference between L and n*dx.
@inline function _cx_cell_distance(x::NamedTuple, p, dx, n)
    @inbounds z, r = x.coordinate[p], x.residual[p]
    origin = iszero(z) && r < 0 ? fma(-Float64(n), Float64(dx), Float64(x.width)) : Float64(z)
    return CUDA.add_rn(origin, r)
end
@inline _cx_cell_coordinate(x::NamedTuple, p, dx, n) =
    CUDA.div_rn(_cx_cell_distance(x, p, dx, n), Float64(dx))

# A positive cubic weight that rounds to zero or a subnormal can
# multiply a large field or marker to a normal contribution.
@inline function _cx_pcs_unresolved(s::Float64)
    r = abs(s)
    return 0 < r < 0x1p-339 && r^3 / 6 < floatmin(Float64)
end

# Reflect the local stencil about the periodic seam. In particular the
# smaller CIC weight is the distance itself. Reflection reverses NGP ties.
@inline function _cx_reflected_weights(shape, s, n)
    a = floor(s)
    r = CUDA.sub_rn(s, a)
    k = unsafe_trunc(Int, a)
    shape isa _CH.NGP && return n - k - Int(r > 0.5), (one(s),)
    base, weights = _cx_weights(shape, s, k, r)
    return n + 1 - base - length(weights), reverse(weights)
end

# Use the rounded quotient only to locate a nearby shape knot. Subtract
# that knot in physical units before adding the displacement. A low part
# smaller than a Float64 ulp of x can still change an NGP cell or the
# entire contribution at the outside node of a spline.
@inline function _cx_knot_weights(status, shape, x, p, d, dx, n, s, active)
    @inbounds z, low = x.coordinate[p], x.residual[p]
    seam = iszero(z) && low < 0
    a = floor(s)
    k = unsafe_trunc(Int, a) + ifelse(seam, n, 0)
    half = shape isa _CH.NGP || shape isa _CH.TSC
    k += Int(!half && CUDA.sub_rn(s, a) >= 0.5)
    knot = Float64(k) + ifelse(half, 0.5, 0.0)
    origin = Float64(ifelse(seam, x.width, z))
    distance = CUDA.add_rn(fma(-knot, Float64(dx), origin), low)
    shape isa _CH.NGP && return k + Int(distance >= 0), (1.0,)

    r = CUDA.div_rn(abs(distance), Float64(dx))
    if shape isa _CH.TSC
        weights = (r^2 / 2, 0.75 - (0.5 - r)^2, (1.0 - r)^2 / 2)
        right = distance > 0 || (iszero(distance) && isodd(k))
        return right ? (k, reverse(weights)) : (k - 1, weights)
    end
    if shape isa _CH.PCS && active
        lost = _ch_zero(r) && !_ch_zero(distance)
        (lost || _cx_pcs_unresolved(r)) && _ch_flag!(status, 3, p, d)
    end
    base, weights = _cx_weights(shape, r, 0, r)
    distance < 0 && return k + 1 - base - length(weights), reverse(weights)
    return k + base, weights
end

@inline _cx_native32(x) = all(a -> a isa AbstractVector{Float32}, x)

@inline function _cx_stencil(status, shape, x::NTuple{D}, p, dx, n, active = true) where {D}
    st = ntuple(Val(D)) do d
        # All public positions and new drift coordinates have passed [0,L).
        s = _cx_cell_coordinate(x[d], p, dx[d], n[d])
        if shape isa _CH.PCS && active
            lost = _ch_zero(s) && !_ch_zero(_cx_cell_distance(x[d], p, dx[d], n[d]))
            if lost || (s isa Float64 && _cx_pcs_unresolved(s))
                _ch_flag!(status, 3, p, d)
            end
        end
        if x[d] isa NamedTuple
            if haskey(x[d], :rounded_quotient)
                -n[d] <= s < 0 && return _cx_reflected_weights(shape, -s, n[d])
            elseif -n[d] <= s < n[d] + 1
                return _cx_knot_weights(status, shape, x[d], p, d, dx[d], n[d], s, active)
            end
        elseif shape isa _CH.CIC && _ch_zero(s) && !_ch_zero(@inbounds(x[d][p]))
            # Reject a lost right weight before either gather or scatter.
            _ch_flag!(status, 3, p, d)
        end
        a = floor(s)
        if !(isfinite(s) && 0 <= a <= n[d])
            _ch_flag!(status, 3, p, d)
            s = a = zero(s)
        end
        if shape isa _CXKernelNGP || (shape isa _CH.NGP && !(x[d] isa NamedTuple))
            rounded = shape isa _CXKernelNGP && shape.rounded
            return _cx_ngp_node(@inbounds(x[d][p]), dx[d], s, a, rounded), (one(s),)
        end
        _cx_weights(shape, s, unsafe_trunc(Int, a), CUDA.sub_rn(s, a))
    end
    if D > 1 && active && shape isa _CH.PCS && _cx_native32(x)
        # The smallest nonzero cubic is at an outside node. Keep the
        # tensor within the existing signed-bin exponent budget, also
        # sufficient for the wide products in force and moment kernels.
        smallest = 1.0
        for (_, w) in st
            smallest *= iszero(w[4]) ? w[1] : min(w[1], w[4])
        end
        smallest < 0x1p-450 && _ch_flag!(status, 3, p, 0)
    end
    return st
end

function _cx_particles!(status, x, v, weight, L, offsets, primed, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            for d in eachindex(x)
                _ch_supported(x[d][p]) && 0 <= x[d][p] < L[d] || _ch_flag!(status, 1, p, d)
                if offsets !== nothing
                    _cx_offset_valid(x[d][p], offsets[d][p], L[d], primed) ||
                        _ch_flag!(status, 1, p, d)
                end
            end
            for c = 1:3
                _ch_supported(v[c][p]) || _ch_flag!(status, 1, p, 3 + c)
            end
            _ch_supported(weight[p]) && weight[p] >= 0 || _ch_flag!(status, 1, p, 7)
        end
    end
    return nothing
end

@inline function _cx_force_at(status, field, x::NTuple{D}, dx, n, shape, p, active = true) where {D}
    # Use the same represented weights and wide products as scatter. A
    # tensor weight below Float32 range can still give a normal force.
    raw = _cx_stencil(status, shape, x, p, dx, n, active)
    # Native Float32 charts give nonzero tensor weights of at least
    # 2^-450, including rescued cubic tails. Their products with Float32
    # fields fit Float64. Residual coordinates need the general checks.
    narrow = D <= 3 && all(a -> eltype(a) === Float32, field) && _cx_native32(x)
    st = map(raw) do (base, weights)
        (base, map(Float64, weights))
    end
    stamp = CartesianIndices(ntuple(d -> length(st[d][2]), Val(D)))
    sample = _CH._gather_vector_stencil(
        st,
        n,
        stamp,
        Float64,
        Val(:periodic),
        narrow ? Val(false) : Val(:loss_flags),
        _CUDARNOps(),
    ) do idx
        @inbounds map(Float64, (field[1][idx...], field[2][idx...], field[3][idx...]))
    end
    result, lost = narrow ? (sample, (false, false, false)) : sample
    return ntuple(Val(3)) do c
        value = eltype(field[c])(result[c])
        # A neutral predictor only needs the signs to replay a stored
        # negative zero. No finite impulse depends on this sample.
        !active && return _ch_supported(value) ? value : zero(value)
        if lost[c] || !_ch_supported(value) || (!iszero(result[c]) && iszero(value))
            _ch_flag!(status, 3, p, c)
        end
        value
    end
end

function _cx_gather!(status, out, field, x::NTuple{D}, dx, n, shape, count) where {D}
    p = _ch_index()
    if p <= count
        force = _cx_force_at(status, field, x, dx, n, shape, p)
        @inbounds for c = 1:3
            out[c][p] = force[c]
        end
    end
    return nothing
end

# On Float32 grids even three perfectly ordinary seam coordinates can
# produce a tensor-product PCS tail below the native atomic range.
# Multiplying 2^-450 by two normal Float32 factors fits Float64.
@inline function _cx_moments(status, st, p, weight, v, ::Type{Float32})
    @inbounds begin
        w = Float64(weight[p])
        return (w, ntuple(c -> CUDA.mul_rn(w, Float64(v[c][p])), 3)...), true
    end
end
@inline _cx_moments(status, st, p, weight, v, ::Type{Float64}) =
    _ch_particle_moments(status, st, p, weight, v)

function _cx_accumulate32!(status, out, raw, q, volume, count)
    i = _ch_index()
    if i <= count
        @inbounds for k = 1:4
            value = CUDA.div_rn(raw[k][i], Float64(volume))
            normalized = Float32(value)
            part = _CH._charge_moment_parts(out[k][i], q, normalized, _CUDARNOps())
            if !_ch_supported(normalized) ||
               (!iszero(value) && iszero(normalized)) ||
               _CH._deposition_product_lost(q, normalized, part.increment) ||
               !_ch_supported(part.value)
                _ch_flag!(status, 5, i, k)
            end
            out[k][i] = part.value
        end
    end
    return nothing
end

function _cx_deposit!(status, raw, x::NTuple{D}, v, weight, dx, n, shape, count) where {D}
    p = _ch_index()
    if p <= count
        st = _cx_stencil(status, shape, x, p, dx, n)
        ops = _CUDARNOps()
        moments, valid = _cx_moments(status, st, p, weight, v, eltype(weight))
        valid || return nothing
        stamp = CartesianIndices(ntuple(d -> length(st[d][2]), Val(D)))
        @inbounds for cell in stamp
            o = Tuple(cell)
            sfactors = ntuple(d -> Float64(st[d][2][o[d]]), Val(D))
            all(_CH._deposition_exact_operand, sfactors) || _ch_flag!(status, 5, p, 0)
            idx = _CH._stencil_node_index(st, n, o, Val(:periodic))
            node = LinearIndices(n)[idx...]
            for k = 1:4
                value = _CH._moment_stencil_value(moments[k], sfactors, ops)
                _ch_deposit_term!(raw, k, node, value)
            end
        end
    end
    return nothing
end

function _cx_boris!(status, xnew, vnew, xmid, x, v, E, B, qm, kick, h, L, offsets, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            value = first(
                _CH._boris_kick_parts(
                    v[1][p],
                    v[2][p],
                    v[3][p],
                    E[1][p],
                    E[2][p],
                    E[3][p],
                    B[1][p],
                    B[2][p],
                    B[3][p],
                    qm,
                    kick,
                    _CUDARNOps(),
                ),
            )
            for c = 1:3
                _ch_supported(value[c]) || _ch_flag!(status, 4, p, c)
                vnew[c][p] = value[c]
            end
            for d in eachindex(x)
                if offsets !== nothing
                    r = offsets.accepted[d][p]
                    # A shape knot can lie inside a Float32 rounding interval.
                    # Keep the addition errors even when the rounded sum has a
                    # nonzero remainder. Drift-only CGL keeps its original map.
                    drift =
                        haskey(offsets, :middle) ? _CH._espic_compensated_drift :
                        _cx_compensated_drift
                    zmid, midtail = drift(x[d][p], r, value[d], h / 2, L[d])
                    z, tail = drift(x[d][p], r, value[d], h, L[d])
                    if !(
                        _ch_supported(zmid) &&
                        0 <= zmid < L[d] &&
                        _ch_supported(z) &&
                        0 <= z < L[d] &&
                        _cx_offset_valid(z, tail, L[d], true)
                    )
                        _ch_flag!(status, 4, p, 3 + d)
                    end
                    if haskey(offsets, :middle)
                        _cx_offset_valid(zmid, midtail, L[d], true) ||
                            _ch_flag!(status, 4, p, 3 + d)
                        offsets.middle[d][p] = midtail
                    end
                    xmid[d][p], xnew[d][p], offsets.proposed[d][p] = zmid, z, tail
                    continue
                end
                for (out, interval) in ((xmid, h / 2), (xnew, h))
                    position = _ch_drift_position(x[d][p], value[d], interval, L[d])
                    if !isfinite(position)
                        _ch_flag!(status, 4, p, 3 + d)
                        return nothing
                    end
                    z = _CH._periodic_coordinate(position, zero(h), L[d], L[d])
                    _ch_supported(z) && 0 <= z < L[d] || _ch_flag!(status, 4, p, 3 + d)
                    out[d][p] = z
                end
            end
        end
    end
    return nothing
end

# Keep each transformed component until all the curls using it have been
# formed. An inactive dimension contributes zero, as does an even Nyquist.
@inline function _cx_derivative(status, i, ik, I, d, value)
    d > length(ik) && return zero(value)
    @inbounds return _ch_derivative(status, value, ik[d][I[d]], i, d)
end

function _cx_mode!(status, out, inputs, ik, component, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            if length(inputs) == 1
                value = _cx_derivative(status, i, ik, I, component, inputs[1][i])
            else
                a = component == 3 ? 1 : component + 1
                b = a == 3 ? 1 : a + 1
                value =
                    _cx_derivative(status, i, ik, I, a, inputs[b][i]) -
                    _cx_derivative(status, i, ik, I, b, inputs[a][i])
            end
            isfinite(value) || _ch_flag!(status, 8, i, component)
            out[i] = value
        end
    end
    return nothing
end
