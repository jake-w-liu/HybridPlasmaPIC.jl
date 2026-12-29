# Sum signed marker contributions, including the background, before rounding
# to grid precision. The integer digits are shared with the plate solver.
_cex_signed(c) = haskey(c, :charge_sum)
_cex_phase(c) = _cexr(c) ? :synchronized_proper_integer : :synchronized_integer
_cex_collision_first(c) = haskey(c, :source_order) && c.source_order === :coulomb_then_bath
_cex_birth_first(c) = haskey(c, :source_order) && c.source_order === :birth_then_bath
function _cex_schema(c)
    _cexr(c) && return 5
    _cex_birth_first(c) && return (_ces_pair_supply(c) === nothing ? 17 : 16)
    _ces_pair_supply(c) === nothing || return (_ces_bath(c) === nothing ? 8 : 14)
    _ces_photo_config(c) === nothing || return (_ces_bath(c) === nothing ? 9 : 15)
    _cex_collision_first(c) && return 12 + Int(_cex_signed(c))
    haskey(c, :source_order) && return 10 + Int(_cex_signed(c))
    _ces_coulomb(c) === nothing || return 6 + Int(_cex_signed(c))
    return 1 + Int(_ces_bath(c) !== nothing) + 2Int(_cex_signed(c))
end
_cex_bins(::Type{Float64}) = _CYP_BINS
_cex_bins(::Type{Float32}) = 56

function _cex_bin_layout(rows, cfg, shape, added = 0)
    prod(cfg.n) <= fld(_CH_INDEX_LIMIT, _cex_bins(typeof(cfg.dt))) ||
        throw(ArgumentError("CUDA signed electrostatic grid exceeds the bin index limit"))
    # A wide cloud can revisit a node on several axes. Even if every marker
    # lands there, at most 2^38 signed 24-bit digits and their carry reach
    # a bin. Include the one fixed background contribution.
    images = prod(m -> cld(_CH.width(shape), m), cfg.n)
    budget = fld((1 << 38) - 1, images)
    for ps in rows
        budget -= length(ps.weight) + added
        budget >= 0 || throw(ArgumentError("CUDA signed electrostatic marker budget exceeded"))
    end
    return nothing
end

@inline function _cex_bin_atom!(bins, stride, slot, value, ::Type{Float64})
    _cyp_bin_add!(bins, stride, slot, value)
    return true
end

# Two normal Float32 factors, a native tensor weight (including
# a rescued PCS tail) and a normal volume give a lower bound of
# 2^(-126*2-450-128) = 2^-830. Wider implicit charts check each atom.
# Allow up to 2 per spline factor. The exponent is then below 387.
# Leave room for roundoff and check the window before indexing. Bin 8
# starts at bit -882, bin 63 ends at 461, including all possible carries.
@inline function _cex_bin_atom!(bins, stride, slot, value, ::Type{Float32})
    iszero(value) && return true
    -830 <= _cesr_exponent(value) <= 388 || return false
    _cyp_bin_add!(bins, stride, slot, value, 8)
    return true
end

@inline _cex_bin_round(bins, stride, slot, ::Type{Float64}) = _cyp_bin_value(bins, stride, slot)

# Round the exact integer sum straight to 24 bits. Rounding to Float64
# first can turn a value just beyond a Float32 midpoint into an exact tie.
@inline function _cex_bin_round(bins, stride, slot, ::Type{Float32})
    sign, index, high, second, third, fourth, sticky =
        _cyp_bin_window(bins, stride, slot, Val(_cex_bins(Float32)))
    index < 0 && return 0.0f0
    lead = 63 - leading_zeros(high)
    power = (index + 8) * _CYP_DIGIT + lead - 1074
    -127 <= power <= 127 || return NaN32
    shift = 23 - lead
    cut = 24 - shift
    significant = (high << shift) | (second >> cut)
    signbits = sign < 0 ? UInt32(0x80000000) : UInt32(0)
    if power == -127
        # The midpoint below the least normal rounds up to that normal.
        significant == _CYP_MASK || return NaN32
        return reinterpret(Float32, signbits | UInt32(0x00800000))
    end
    roundbit = (second >> (cut - 1)) & UInt64(1)
    sticky |= third != 0 || fourth != 0 || (second & ((UInt64(1) << (cut - 1)) - UInt64(1))) != 0
    if roundbit != 0 && (sticky || isodd(significant))
        significant += UInt64(1)
        if significant == (UInt64(1) << 24)
            significant >>= 1
            power += 1
            power <= 127 || return NaN32
        end
    end
    expbits = UInt32(power + 127) << 23
    return reinterpret(Float32, signbits | expbits | (UInt32(significant) & 0x007fffff))
end

function _cex_bin_background!(status, bins, bg, count)
    i = _ch_index()
    if i <= count
        _cex_bin_atom!(bins, count, i, Float64(bg), typeof(bg)) || _ch_flag!(status, 5, i, 1)
    end
    return nothing
end

function _cex_bin_deposit!(
    status,
    bins,
    x::NTuple{D},
    weight,
    q,
    volume,
    dx,
    n,
    shape,
    partner,
    count,
) where {D}
    p = _ch_index()
    if p <= count
        _cex_coincident(x, p, partner) && return nothing
        stencil = _cx_stencil(status, shape, x, p, dx, n)
        stamp = CartesianIndices(ntuple(d -> length(stencil[d][2]), Val(D)))
        @inbounds for cell in stamp
            o = Tuple(cell)
            factors = ntuple(d -> Float64(stencil[d][2][o[d]]), Val(D))
            atom, valid =
                _cesr_product((Float64(q), Float64(weight[p]), factors...), Float64(volume))
            node = _CH._stencil_node_index(stencil, n, o, Val(:periodic))
            if !(valid && _cex_bin_atom!(bins, prod(n), LinearIndices(n)[node...], atom, typeof(q)))
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
        end
    end
    return nothing
end

function _cex_bin_finish!(status, rho, bins, replay, count)
    i = _ch_index()
    if i <= count
        value = _cex_bin_round(bins, count, i, eltype(rho))
        @inbounds begin
            valid = _ch_supported(value)
            valid && (!replay || isequal(value, rho[i])) || _ch_flag!(status, 5, i, 3)
            # The batched FFT can run before the host reads the error.
            replay || (rho[i] = valid ? value : zero(value))
        end
    end
    return nothing
end

function _cex_signed_scatter!(st, f, rows, positions, replay, source; reset_status = true)
    g, bins, c = st.g, st.raw, st.configuration
    label = "signed electrostatic scatter"
    count = length(f.rho)
    reset_status && fill!(st.status, Int64(0))
    fill!(bins, Int64(0))
    if !iszero(c.background_charge)
        _ch_enqueue!(st, label, _cex_bin_background!, count, bins, c.background_charge)
    end
    for (s, (ps, x)) in enumerate(zip(rows, positions))
        (iszero(ps.q) || isempty(ps.weight)) && continue
        _ch_enqueue!(
            st,
            label,
            _cex_bin_deposit!,
            length(ps.weight),
            bins,
            x,
            ps.weight,
            ps.q,
            g.volume,
            g.dx,
            g.n,
            _cx_kernel_shape(st),
            _cex_partner(positions, source, s),
        )
    end
    _ch_enqueue!(st, label, _cex_bin_finish!, count, f.rho, bins, replay)
    replay && _ch_status!(st.status, st.stream, label)
    return nothing
end
