# Give each sign and electric time level its own lane. Even at the largest
# admitted grid, each lane receives at most two digits per node.
const _MVM_CURRENT_RECEIPT_LENGTH = 4 * _MVM_LAYER_BIN_COUNT

_mvm_current_config(cfg) = get(cfg, :prescribed_current, nothing)

function _mvm_allocate_current(cfg)
    _mvm_current_config(cfg) === nothing && return nothing
    nodes = _mvm_nodes(cfg)
    accepted, candidate = _mvm_pair(nodes), _mvm_pair(nodes)
    foreach(a -> fill!(a, 0.0f0), (accepted..., candidate...))
    return _MetalVacuumCurrent(
        accepted,
        candidate,
        _MESFlag(undef, _MVM_CURRENT_RECEIPT_LENGTH),
        Vector{UInt32}(undef, _MVM_CURRENT_RECEIPT_LENGTH),
    )
end

_mvm_current_arrays(::Nothing) = ()
_mvm_current_arrays(source::_MetalVacuumCurrent) =
    (source.accepted..., source.candidate..., source.bins)

function _mvm_current_storage(::Nothing, st)
    _mvm_current_config(st.configuration) === nothing ||
        throw(ArgumentError("$_MVM_CONTEXT prescribed current storage is missing"))
    return nothing
end

function _mvm_current_storage(source::_MetalVacuumCurrent, st)
    cfg, dev = st.configuration, st.device
    _mvm_current_config(cfg) === :resident_transverse_nodal_impulse_v1 && st.layer !== nothing ||
        throw(ArgumentError("$_MVM_CONTEXT prescribed current requires its active PEC layer"))
    nodes = _mvm_nodes(cfg)
    foreach(
        a -> _mes_storage_leaf(a, nodes, dev; owner = _MVM_CONTEXT),
        (source.accepted..., source.candidate...),
    )
    _mes_storage_leaf(source.bins, _MVM_CURRENT_RECEIPT_LENGTH, dev; owner = _MVM_CONTEXT)
    length(source.receipt) == _MVM_CURRENT_RECEIPT_LENGTH ||
        throw(DimensionMismatch("$_MVM_CONTEXT source work receipt dimensions differ"))
    return nothing
end

function _mvm_current_values!(flag, nodes, impulse)
    i = _mes_index()
    if i <= nodes
        wall = i == 1 || i == nodes
        @inbounds for c = 1:2
            value = impulse[c][i]
            _mes_supported(value) && (!wall || _mes_zero(value)) || _mes_mark!(flag)
        end
    end
    return nothing
end

function _mvm_validate_current!(st, impulse)
    _mes_launch!(st, _mvm_current_values!, _mvm_nodes(st.configuration), impulse)
    _mes_ready!(st, "prescribed transverse current including PEC endpoints"; owner = _MVM_CONTEXT)
    return nothing
end

function _mvm_prepare_current!(::Nothing, st, impulse)
    impulse === nothing ||
        throw(ArgumentError("$_MVM_CONTEXT current impulse requires prescribed_current=true"))
    return nothing
end

function _mvm_prepare_current!(source::_MetalVacuumCurrent, st, impulse)
    if impulse === nothing
        foreach(a -> fill!(a, 0.0f0), source.candidate)
        return nothing
    end
    impulse isa NTuple{2,_MESF} || throw(
        ArgumentError(
            "$_MVM_CONTEXT current impulse requires two private Metal Float32 nodal vectors",
        ),
    )
    nodes = _mvm_nodes(st.configuration)
    foreach(a -> _mes_storage_leaf(a, nodes, st.device; owner = _MVM_CONTEXT), impulse)
    owned = _mvm_owned(st)
    for a in impulse, b in owned
        (a === b || a.data[] === b.data[] || Base.mightalias(a, b)) &&
            throw(ArgumentError("$_MVM_CONTEXT current impulse aliases owned device storage"))
    end
    foreach(copyto!, source.candidate, impulse)
    _mvm_validate_current!(st, source.candidate)
    return source.candidate
end

_mvm_publish_current!(::Nothing) = nothing
function _mvm_publish_current!(source::_MetalVacuumCurrent)
    source.accepted, source.candidate = source.candidate, source.accepted
    return nothing
end

@inline _mvm_current_electric(ey, ez, ::Nothing, i) = (ey, ez, true)

@inline function _mvm_subtract_impulse(value, impulse)
    _mes_zero(impulse) && return value, true
    return _mes_add(value, -impulse)
end

@inline function _mvm_current_electric(ey, ez, impulse, i)
    @inbounds y, yok = _mvm_subtract_impulse(ey, impulse[1][i])
    @inbounds z, zok = _mvm_subtract_impulse(ez, impulse[2][i])
    return y, z, yok && zok
end

@inline function _mvm_current_product!(flag, bins, base, bound, impulse, electric)
    signs = reinterpret(UInt32, impulse) ⊻ reinterpret(UInt32, electric)
    slot = iszero(signs & 0x80000000) ? base : base + _MVM_LAYER_BIN_COUNT
    return _mvm_layer_product_bins!(
        flag,
        bins,
        slot,
        bound,
        _mes_bits(impulse),
        _mes_bits(electric),
    )
end

function _mvm_current_work_tally!(flag, nodes, bins, impulse, before, after, bound)
    i = _mes_index()
    if i <= nodes && !_mes_failed(flag)
        @inbounds for c = 1:2
            sample, left, right = impulse[c][i], before[c][i], after[c][i]
            if !(_mes_supported(sample) && _mes_supported(left) && _mes_supported(right))
                _mes_mark!(flag)
                continue
            end
            _mes_zero(sample) && continue
            _mvm_current_product!(flag, bins, 0, bound, sample, left)
            _mvm_current_product!(flag, bins, 2 * _MVM_LAYER_BIN_COUNT, bound, sample, right)
        end
    end
    return nothing
end

function _mvm_current_work!(source::_MetalVacuumCurrent, st, impulse, before, after)
    cfg = st.configuration
    nodes = _mvm_nodes(cfg)
    bound = _mvm_layer_bin_headroom(nodes)
    fill!(source.bins, UInt32(0))
    _mes_launch!(st, _mvm_current_work_tally!, nodes, source.bins, impulse, before, after, bound)
    _mes_ready!(st, "prescribed transverse current work"; owner = _MVM_CONTEXT)
    copyto!(source.receipt, source.bins)
    totals = ntuple(i -> _mvm_layer_decode_sum(source.receipt, i, bound), 4)
    return (_MES._exact_rational(only(cfg.dx)) / 2) *
           (totals[1] - totals[2] + totals[3] - totals[4])
end
