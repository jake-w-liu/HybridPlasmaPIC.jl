const _CYV_CURRENT_RECEIPT_LENGTH = 2 * _CYV_BIN_COUNT

_cyv_current_config(cfg) = get(cfg, :prescribed_current, nothing)

function _cyv_allocate_current(cfg)
    _cyv_current_config(cfg) === nothing && return nothing
    nodes = _cyv_nodes(cfg)
    accepted, candidate = _cyv_pair(nodes), _cyv_pair(nodes)
    foreach(a -> fill!(a, 0.0), (accepted..., candidate...))
    return _CUDAVacuumCurrent(
        accepted,
        candidate,
        _CHStatus(undef, _CYV_CURRENT_RECEIPT_LENGTH),
        Vector{Int64}(undef, _CYV_CURRENT_RECEIPT_LENGTH),
    )
end

_cyv_current_arrays(::Nothing) = ()
_cyv_current_arrays(source::_CUDAVacuumCurrent) =
    (source.accepted..., source.candidate..., source.bins)

_cyv_current_storage(::Nothing, st) = nothing
function _cyv_current_storage(source::_CUDAVacuumCurrent, st)
    cfg = st.configuration
    _cyv_current_config(cfg) === :resident_transverse_nodal_impulse_v1 && st.layer !== nothing ||
        throw(ArgumentError("$_CYV_CONTEXT prescribed current requires its active PEC layer"))
    foreach(
        a -> _ch_leaf(a, _cyv_nodes(cfg), st.context, st.device),
        (source.accepted..., source.candidate...),
    )
    _ch_leaf(source.bins, _CYV_CURRENT_RECEIPT_LENGTH, st.context, st.device)
    length(source.receipt) == _CYV_CURRENT_RECEIPT_LENGTH ||
        throw(DimensionMismatch("$_CYV_CONTEXT source work receipt dimensions differ"))
    return nothing
end

function _cyv_current_values!(status, impulse, nodes)
    i = _ch_index()
    if i <= nodes
        wall = i == 1 || i == nodes
        @inbounds for c = 1:2
            value = impulse[c][i]
            _ch_supported(value) && (!wall || _ch_zero(value)) || _ch_flag!(status, 2, i, c)
        end
    end
    return nothing
end

function _cyv_validate_current(st, impulse)
    _ch_launch!(
        st,
        "prescribed transverse current including PEC endpoints",
        _cyv_current_values!,
        _cyv_nodes(st.configuration),
        impulse,
    )
    return nothing
end

function _cyv_prepare_current!(::Nothing, st, impulse)
    impulse === nothing ||
        throw(ArgumentError("$_CYV_CONTEXT current impulse requires prescribed_current=true"))
    return nothing
end

function _cyv_prepare_current!(source::_CUDAVacuumCurrent, st, impulse)
    if impulse === nothing
        foreach(a -> fill!(a, 0.0), source.candidate)
        return nothing
    end
    impulse isa NTuple{2,_CHF} || throw(
        ArgumentError("$_CYV_CONTEXT current impulse requires two resident Float64 nodal vectors"),
    )
    foreach(a -> _ch_leaf(a, _cyv_nodes(st.configuration), st.context, st.device), impulse)
    for a in impulse, b in _cyv_owned(st)
        _ch_alias(a, b) &&
            throw(ArgumentError("$_CYV_CONTEXT current impulse aliases owned device storage"))
    end
    foreach(copyto!, source.candidate, impulse)
    _cyv_validate_current(st, source.candidate)
    return source.candidate
end

_cyv_publish_current!(::Nothing) = nothing
function _cyv_publish_current!(source::_CUDAVacuumCurrent)
    source.accepted, source.candidate = source.candidate, source.accepted
    return nothing
end

@inline _cyv_current_electric(ey, ez, ::Nothing, i) = (ey, ez, true)

@inline function _cyv_subtract_impulse(value, increment)
    result = _ch_zero(increment) ? value : CUDA.sub_rn(value, increment)
    resolved = _ch_supported(result) && (!_ch_zero(result) || value == increment)
    return result, resolved
end

@inline function _cyv_current_electric(ey, ez, impulse, i)
    @inbounds y, oky = _cyv_subtract_impulse(ey, impulse[1][i])
    @inbounds z, okz = _cyv_subtract_impulse(ez, impulse[2][i])
    return y, z, oky && okz
end

@inline function _cyv_current_work_bins!(bins, impulse, electric)
    i, e = reinterpret(UInt64, impulse), reinterpret(UInt64, electric)
    base = iszero((i ⊻ e) & 0x8000000000000000) ? 0 : _CYV_BIN_COUNT
    return _cyv_layer_product_bins!(bins, base, i & 0x7fffffffffffffff, e & 0x7fffffffffffffff)
end

function _cyv_current_work_tally!(status, bins, impulse, before, after, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds for c = 1:2
            sample, left, right = impulse[c][i], before[c][i], after[c][i]
            if !(_ch_supported(sample) && _ch_supported(left) && _ch_supported(right))
                _ch_flag!(status, 2, i, c)
                continue
            end
            _ch_zero(sample) && continue
            _cyv_current_work_bins!(bins, sample, left)
            _cyv_current_work_bins!(bins, sample, right)
        end
    end
    return nothing
end

function _cyv_current_work!(st, impulse, before, after)
    source, cfg = st.current, st.configuration
    nodes = _cyv_nodes(cfg)
    bound = _cyv_bin_headroom(nodes, 4)
    fill!(source.bins, Int64(0))
    _ch_launch!(
        st,
        "prescribed transverse current work",
        _cyv_current_work_tally!,
        nodes,
        source.bins,
        impulse,
        before,
        after,
    )
    copyto!(source.receipt, source.bins)
    positive = _cyv_decode_binary_sum(source.receipt, 1, bound)
    negative = _cyv_decode_binary_sum(source.receipt, 2, bound)
    return (_CH._exact_rational(only(cfg.dx)) / 2) * (positive - negative)
end
