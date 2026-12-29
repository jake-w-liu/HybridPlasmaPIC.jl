const _DCP_WIND_LIMIT = Int64(1) << 52
@inline _dcp_routed_words(T) = _dcp_words(T) + 1

@inline function _dcp_binary(x::Float64)
    word = reinterpret(UInt64, x)
    sig = (word & 0x000fffffffffffff) | 0x0010000000000000
    exponent = Int((word >>> 52) & 0x7ff) - 1075
    return sig, exponent
end

# A 53-by-53-bit multiply, using ordinary CUDA UInt64 operations only.
@inline function _dcp_double_mul(a::UInt64, b::UInt64)
    mask = UInt64(0xffffffff)
    a0, a1 = a & mask, a >>> 32
    b0, b1 = b & mask, b >>> 32
    low = a0 * b0
    cross0, cross1 = a0 * b1, a1 * b0
    middle = (low >>> 32) + (cross0 & mask) + (cross1 & mask)
    high = a1 * b1 + (cross0 >>> 32) + (cross1 >>> 32) + (middle >>> 32)
    return high, (low & mask) | (middle << 32)
end

@inline function _dcp_shift_sig(sig::UInt64, shift::Int)
    # Callers restrict shift to 0:53, so the shifted 53-bit divisor fits
    # two words and no branch depends on a shift by a full word.
    high = shift == 0 ? UInt64(0) : sig >>> (64 - shift)
    return high, sig << shift
end

@inline _dcp_limb_ge(hi, lo, qhi, qlo) = hi > qhi || (hi == qhi && lo >= qlo)

@inline function _dcp_pack_remainder(hi::UInt64, lo::UInt64, exponent::Int)
    hi == 0 && lo == 0 && return (0.0, true)
    bits = hi == 0 ? 64 - leading_zeros(lo) : 128 - leading_zeros(hi)
    exponent + bits - 1 >= -1022 || return (0.0, false)
    shift = max(0, bits - 53)
    significand = lo
    if shift > 0
        significand = (hi << (64 - shift)) | (lo >>> shift)
        discarded = lo & ((UInt64(1) << shift) - UInt64(1))
        halfway = UInt64(1) << (shift - 1)
        if discarded > halfway || (discarded == halfway && isodd(significand))
            significand += UInt64(1)
        end
    end
    value = ldexp(Float64(significand), Int32(exponent + shift))
    return value, _ch_supported(value) && !_ch_zero(value)
end

# Divide the exact dyadic product of normal positive h and |v| by normal L.
# A quotient smaller than 2^52 is representable as an integer and as Float64.
# The remainder is rounded once after integer division, even if h*|v| overflows.
@inline function _dcp_drift_residue(h::Float64, v::Float64, L::Float64)
    _ch_zero(v) && return (0.0, Int64(0), true)
    a, ea = _dcp_binary(h)
    b, eb = _dcp_binary(abs(v))
    c, ec = _dcp_binary(L)
    exponent = ea + eb
    shift = ec - exponent
    # A negative shift puts the quotient above 2^52 even with the
    # smallest product significand and the largest divisor significand.
    shift < 0 && return (0.0, Int64(0), false)
    hi, lo = _dcp_double_mul(a, b)
    if shift <= 1
        bound_hi, bound_lo = _dcp_shift_sig(c, shift + 52)
        _dcp_limb_ge(hi, lo, bound_hi, bound_lo) && return (0.0, Int64(0), false)
    end
    quotient = Int64(0)
    # A wider divisor is strictly above the maximum 106-bit product.
    for bit = min(51, 53 - shift):-1:0
        d_hi, d_lo = _dcp_shift_sig(c, shift + bit)
        if _dcp_limb_ge(hi, lo, d_hi, d_lo)
            hi -= d_hi + UInt64(lo < d_lo)
            lo -= d_lo
            quotient |= Int64(1) << bit
        end
    end
    remainder, resolved = _dcp_pack_remainder(hi, lo, exponent)
    if remainder == L
        # Represent the same rounded end of the local interval as the
        # beginning of the next interval.
        return 0.0, quotient + Int64(1), resolved
    end
    return remainder, quotient, resolved && 0 <= remainder < L
end

# A product of two binary32 significands has at most 48 bits. Its exact
# dyadic remainder has at most that many bits and is in binary64 range.
# Reuse the integer divider and round the remainder once to binary32 before
# adding it to the position. The winding uses the same integer limit.
@inline function _dcp_drift_residue(h::Float32, v::Float32, L::Float32)
    exact, quotient, valid = _dcp_drift_residue(Float64(h), Float64(v), Float64(L))
    # An exact value just below floatmin could round up to floatmin.
    # Reject it under the same pre-rounding rule as the wider divider.
    if !valid || (0 < exact < Float64(floatmin(Float32)))
        return 0.0f0, Int64(0), false
    end
    remainder, represented = _cye_store(exact, Float32)
    if remainder == L
        return 0.0f0, quotient + Int64(1), represented
    end
    return remainder, quotient, represented
end

@inline function _dcp_negative_endpoint(x, remainder, L)
    # Here 0 <= x < remainder < L. Subtract nearby values first when
    # L - remainder is exact, even for a very small wrapped endpoint.
    if remainder >= L / 2
        return CUDA.add_rn(CUDA.sub_rn(L, remainder), x)
    end
    gap, lost = _CH._eft_fast_two_sum(remainder, -x)
    value, tail = _CH._eft_fast_two_sum(L, -gap)
    # The exact endpoint is value + tail - lost. Both L and value are
    # larger than gap, so tail is a multiple of gap's ulp. The correction
    # from lost (at most half that ulp) can change a nonzero tail's
    # rounding only at the exact midpoint to the adjacent float.
    iszero(tail) && return CUDA.sub_rn(value, lost)
    if !iszero(lost) && signbit(lost) != signbit(tail)
        twice = CUDA.add_rn(tail, tail)
        adjacent = CUDA.add_rn(value, twice)
        CUDA.sub_rn(adjacent, value) == twice && return adjacent
    end
    return value
end

@inline function _dcp_general_wrap(x, h, v, L)
    remainder, quotient, resolved = _dcp_drift_residue(h, v, L)
    resolved || return (zero(x), Int64(0), false)
    return _dcp_wrap_residue(x, remainder, quotient, v < 0, L)
end

# The neighbor path has already rounded its signed displacement. Use
# the same single rounding at the seam as the unrestricted router, with
# no product division on this path.
@inline function _dcp_wrap_residue(x, remainder, quotient, negative, L)
    if negative
        if remainder <= x
            return CUDA.sub_rn(x, remainder), -quotient, true
        end
        value = _dcp_negative_endpoint(x, remainder, L)
        return value >= L ? (zero(x), -quotient, true) : (value, -quotient - Int64(1), true)
    end
    # A crossing requires the larger operand to be at least L/2, so
    # subtracting it from L is exact. Subtracting x first can round a
    # wrapped endpoint onto the neighboring cell.
    room = CUDA.sub_rn(L, max(x, remainder))
    small = min(x, remainder)
    if small >= room
        return CUDA.sub_rn(small, room), quotient + Int64(1), true
    end
    value = CUDA.add_rn(x, remainder)
    return value >= L ? (zero(x), quotient + Int64(1), true) : (value, quotient, true)
end

# Binary search for the zero-based owner of a cell in 1:uppers[end].
# The same code runs on a device owner table and on an ordinary host Vector.
@inline function _dcp_layout_rank(uppers, cell)
    lo, hi = 1, length(uppers)
    while lo < hi
        mid = (lo + hi) >>> 1
        if cell <= @inbounds(uppers[mid])
            hi = mid
        else
            lo = mid + 1
        end
    end
    return lo - 1
end

@inline function _dcp_path_means(base0, f0, base1, f1, n, weight, q, wind)
    charge, charged = _cye_product(Float64(weight), Float64(q))
    charged || return (0.0, 0.0, false)
    _ch_zero(charge) && return (0.0, 0.0, true)
    # Fold the winding into the cell displacement before normalizing so a
    # small crossing does not subtract two independently rounded periods.
    cells = CUDA.fma_rn(Float64(wind), Float64(n), Float64(base1 - base0))
    fraction = CUDA.sub_rn(f1, f0)
    travel = if cells == 1.0 && f1 < f0
        CUDA.add_rn(CUDA.sub_rn(1.0, f0), f1)
    elseif cells == -1.0 && f1 > f0
        -CUDA.add_rn(CUDA.sub_rn(1.0, f1), f0)
    else
        CUDA.add_rn(cells, fraction)
    end
    periods = CUDA.div_rn(travel, Float64(n))
    _ch_supported(travel) && _ch_supported(periods) && (_ch_zero(travel) || !_ch_zero(periods)) ||
        return (0.0, 0.0, false)
    winding, winding_ok = _cye_product(charge, Float64(wind))
    impulse, impulse_ok = _cye_product(charge, periods)
    return winding, impulse, winding_ok && impulse_ok
end

function _dcp_general_drift!(
    status,
    xnext,
    vxnext,
    masks,
    destinations,
    windings,
    x,
    vx,
    weight,
    E,
    q,
    kick,
    h,
    L,
    dx,
    n,
    uppers,
    rank,
    lower,
    upper,
    shape,
    halo,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            oldbase, oldfraction, valid = _dcp_location(x[p], L, dx, n)
            old = _CH._wrapped_cell(oldbase, n)
            if !(valid && lower <= old <= upper)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            half, kicked = _dcp_kick(shape, vx[p], E, halo, old, lower, kick, x[p], L, dx, n)
            if !kicked
                _ch_flag!(status, 4, p, 2)
                return nothing
            end
            wrapped, wind, resolved = _dcp_general_wrap(x[p], h, half, L)
            if !(
                resolved &&
                _ch_supported(wrapped) &&
                0 <= wrapped < L &&
                abs(wind) <= _DCP_WIND_LIMIT
            )
                _ch_flag!(status, 4, p, 3)
                return nothing
            end
            base, fraction, located = _dcp_location(wrapped, L, dx, n)
            if !located
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            winding_charge, impulse, budget =
                _dcp_path_means(oldbase, oldfraction, base, fraction, n, weight[p], q, wind)
            if !budget
                _ch_flag!(status, 4, p, 5)
                return nothing
            end
            owner = _dcp_layout_rank(uppers, _CH._wrapped_cell(base, n))
            xnext[p], vxnext[p] = wrapped, half
            destinations[p] = Int32(owner)
            masks[1][p], masks[2][p] = Int32(owner == rank), Int32(owner != rank)
            windings[1][p], windings[2][p] = winding_charge, impulse
        end
    end
    return nothing
end

function _dcp_pack_routed!(
    status,
    send,
    mask,
    scan,
    destination,
    x,
    vx,
    v2,
    v3,
    weight,
    id,
    tag,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds if !iszero(mask[p])
            stride = _dcp_routed_words(eltype(x))
            offset = stride * (Int(scan[p]) - 1)
            if !(0 <= offset <= length(send) - stride)
                _ch_flag!(status, 4, p, 6)
                return nothing
            end
            record = _dcp_record(x[p], vx[p], v2[p], v3[p], weight[p], id[p], tag[p])
            _dcp_store_record!(send, offset, record)
            send[offset+stride] = UInt64(destination[p])
        end
    end
    return nothing
end

function _dcp_prepare_general!(st, h, shape, halo)
    cfg, slab = st.configuration, st.slab
    L, dx, n = only(cfg.L), only(cfg.dx), only(cfg.n)
    return _dcp_gpu(st, "arbitrary drift, winding and rank departure packing") do
        map(eachindex(st.species)) do s
            ps, w = st.species[s], st.motion[s]
            np = length(ps.weight)
            if np == 0
                return (kept = 0, sent = 0, packets = UInt64[], winding = (0.0, 0.0))
            end
            extra = w.arbitrary
            _ch_launch!(
                st,
                "slab arbitrary periodic drift",
                _dcp_general_drift!,
                np,
                w.x,
                w.vx,
                w.masks,
                extra.destination,
                extra.winding,
                only(ps.x),
                ps.v[1],
                ps.weight,
                st.fields.Ex,
                ps.q,
                cfg.half_kick[s],
                h,
                L,
                dx,
                n,
                st.owners,
                st.rank,
                slab.lower,
                slab.upper,
                shape,
                halo,
            )
            for c = 1:2
                accumulate!(+, w.scan[c], w.masks[c])
            end
            kept, sent = ntuple(c -> Int(_dcp_scalar(w.scan[c], np, st)), 2)
            0 <= kept <= np && 0 <= sent <= np && kept + sent == np ||
                throw(ArgumentError("MPI/CUDA slab arbitrary migration partition lost particles"))
            winding = map(a -> _dcp_native(sum(a), "local winding reduction"), extra.winding)
            if iszero(sent)
                return (kept = kept, sent = sent, packets = UInt64[], winding = winding)
            end
            packet = _CHI(undef, _dcp_routed_words(typeof(h)) * sent)
            _ch_launch!(
                st,
                "slab destination packing",
                _dcp_pack_routed!,
                np,
                packet,
                w.masks[2],
                w.scan[2],
                extra.destination,
                w.x,
                w.vx,
                ps.v[2],
                ps.v[3],
                ps.weight,
                ps.id,
                ps.tag,
            )
            return (kept = kept, sent = sent, packets = Array(packet), winding = winding)
        end
    end
end

function _dcp_routed_send(p, st, T = Float64)
    stride = _dcp_routed_words(T)
    payload = _dcp_words(T)
    nwords = length(p.packets)
    nwords == stride * p.sent ||
        throw(ArgumentError("MPI/CUDA slab routed departure packet size differs"))
    counts = zeros(Cint, st.size)
    for offset = 0:stride:nwords-1
        target = p.packets[offset+stride]
        target < UInt64(st.size) && target != UInt64(st.rank) ||
            throw(ArgumentError("MPI/CUDA slab departure destination is invalid"))
        index = Int(target) + 1
        counts[index] = _CH._check_mpi_count(Int(counts[index]) + payload, "routed send words")
    end
    offsets, count = _CH._mpi_byte_displacements(counts)
    words = Vector{UInt64}(undef, count)
    cursors = Int.(offsets) .+ 1
    for offset = 0:stride:nwords-1
        dest = Int(p.packets[offset+stride]) + 1
        copyto!(words, cursors[dest], p.packets, offset + 1, payload)
        cursors[dest] += payload
    end
    return counts, offsets, words
end

function _dcp_route_general(st, packed)
    return map(packed) do p
        send_counts, send_offsets, send = _dcp_stage(st, "rank-routed migrant preparation") do
            _dcp_routed_send(p, st, typeof(st.configuration.dt))
        end
        _dcp_exchange_routed(st, send_counts, send_offsets, send, p.kept)
    end
end

function _dcp_exchange_routed(st, send_counts, send_offsets, send, kept)
    payload = _dcp_words(typeof(st.configuration.dt))
    recv_counts = _DCPMPI.Alltoall(_DCPMPI.UBuffer(send_counts, 1), st.comm)
    recv_offsets, recv = _dcp_stage(st, "rank-routed arrival allocation") do
        all(c -> c >= 0 && rem(c, payload) == 0, recv_counts) && iszero(recv_counts[st.rank+1]) ||
            throw(ArgumentError("MPI/CUDA slab routed arrival word count is invalid"))
        offsets, count = _CH._mpi_byte_displacements(recv_counts)
        kept + count ÷ payload <= _DCP_LIMIT ||
            throw(ArgumentError("MPI/CUDA slab routed arrivals exceed local capacity"))
        offsets, Vector{UInt64}(undef, count)
    end
    return _DCPMPI.Alltoallv!(
        _DCPMPI.VBuffer(send, send_counts, send_offsets),
        _DCPMPI.VBuffer(recv, recv_counts, recv_offsets),
        st.comm,
    )
end

function _dcp_winding_report(st, packed)
    local_winding = _dcp_stage(st, "local winding channel reduction") do
        Q = _CH._exact_rational
        map(1:2) do c
            exact = sum(p -> Q(p.winding[c]), packed; init = zero(Rational{BigInt}))
            _dcp_native(_CH._from_exact(Float64, exact), "local winding receipt")
        end
    end
    gathered = _DCPMPI.Allgather(local_winding, st.comm)
    return _dcp_stage(st, "global winding channel reduction") do
        ntuple(2) do c
            exact = _CH._exact_float_sum(view(gathered, c:2:length(gathered)))
            _dcp_native(_CH._from_exact(Float64, exact), "global winding receipt")
        end
    end
end
