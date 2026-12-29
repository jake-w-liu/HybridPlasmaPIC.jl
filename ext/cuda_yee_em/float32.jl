# Single precision uses three or four persistent displacement buffers per
# population. Only the closing and opening low words are public history.
# Drift carries the low word, whereas both gather and charge see the same
# published Float32 coordinate. Scratch is never swapped during a replay.
struct _CYEOffsets
    accepted::Vector{_CHF}
    previous::Vector{_CHF}
    odd::Vector{_CHF}
    even::Union{Nothing,Vector{_CHF}}
end

function _cye_offsets(cfg, counts, saved = nothing)
    cfg.dt isa Float32 || return nothing
    bank() = map(_ch_float, counts)
    load_or_zero(name) =
        saved === nothing ? map(n -> fill!(_ch_float(n), 0.0), counts) :
        map(_ch_device_vector, getproperty(saved, name))
    return _CYEOffsets(
        load_or_zero(:offsets),
        load_or_zero(:previous_offsets),
        bank(),
        haskey(cfg, :subcycles) ? bank() : nothing,
    )
end

_cye_offset_banks(r) =
    r.even === nothing ? (r.accepted, r.previous, r.odd) : (r.accepted, r.previous, r.odd, r.even)
_cye_offset_arrays(r) = r === nothing ? () : Iterators.flatten(_cye_offset_banks(r))
_cye_wide_arrays(w) = w === nothing ? () : (w.rho, w.impulse...)

function _cye_offset_storage(st, species, bound)
    r = st.offsets
    (r !== nothing) == (st.dt isa Float32) ||
        throw(ArgumentError("CUDA Yee EM displacement policy differs"))
    r === nothing && return nothing
    (r.even !== nothing) == (st.cycles !== nothing) ||
        throw(ArgumentError("CUDA Yee EM fine displacement workspace differs"))
    for bank in _cye_offset_banks(r)
        length(bank) == length(species) ||
            throw(ArgumentError("CUDA Yee EM displacement population count differs"))
        for (i, a) in enumerate(bank)
            _ch_leaf(a, bound ? st.counts[i] : length(a), st.context, st.device)
        end
    end
    return nothing
end

function _cye_check_offsets!(st, species)
    st.offsets === nothing && return nothing
    for (ps, a) in zip(species, st.offsets.accepted)
        _ch_launch!(
            st,
            "Yee EM represented drift",
            _cye_check_offsets_kernel!,
            length(a),
            only(ps.x),
            a,
            only(st.g.L),
            st.step > 0,
        )
    end
    return nothing
end

function _cye_check_offsets_kernel!(status, x, offset, L, primed, count)
    i = _ch_index()
    if i <= count
        @inbounds _cx_offset_valid(x[i], offset[i], L, primed) || _ch_flag!(status, 4, i, 4)
    end
    return nothing
end

function _cye_stage_offsets(r, i, k; replay = false)
    r === nothing && return nothing
    first = replay ? r.previous : r.accepted
    input = k == 1 ? first : isodd(k) ? r.even : r.odd
    output = isodd(k) ? r.odd : r.even
    return input[i], output[i]
end

function _cye_advance_offsets(r, cfg)
    r === nothing && return nothing
    return isodd(get(cfg, :subcycles, 1)) ? _CYEOffsets(r.odd, r.accepted, r.previous, r.even) :
           _CYEOffsets(r.even, r.accepted, r.odd, r.previous)
end

@inline _cye_drift_endpoint(x, vx, h, L, dx, ::Nothing, p) = _cye_drift_endpoint(x, vx, h, L, dx)

@inline function _cye_drift_endpoint(x, vx, h, L, dx, offsets::Tuple, p)
    # Both factors are binary32, so their product is exact in binary64.
    distance = CUDA.mul_rn(Float64(h), Float64(vx))
    abs(distance) < Float64(dx) / 2 || return (x, 0, distance, 4)
    @inbounds wrapped, tail = _cx_compensated_drift(x, offsets[1][p], vx, h, L)
    _ch_supported(wrapped) && 0 <= wrapped < L && _cx_offset_valid(wrapped, tail, L, true) ||
        return (wrapped, 0, distance, 5)
    @inbounds offsets[2][p] = tail
    # A coordinate immediately below L can round to zero. Lift the two
    # stored endpoints, not the unrounded low words, across that seam.
    winding = distance > 0 && wrapped < x ? 1 : distance < 0 && wrapped > x ? -1 : 0
    return wrapped, winding, distance, 0
end

@inline function _cye_store(value, ::Type{T}) where {T}
    output = T(value)
    return output, _ch_supported(output) && (iszero(value) || !iszero(output))
end

function _cye_store_wide!(status, out, raw, count)
    i = _ch_index()
    if i <= count
        @inbounds for d in eachindex(out)
            value, valid = _cye_store(raw[d][i], Float32)
            valid || _ch_flag!(status, 5, i, d)
            out[d][i] = value
        end
    end
    return nothing
end

function _cye_finish_deposit!(st, label, out, raw, n)
    if st.wide === nothing
        _ch_launch!(st, label, _ch_vector_values!, n, out)
    else
        _ch_launch!(st, label, _cye_store_wide!, n, out, raw)
    end
    return nothing
end
