# Exact binary32 products share the quantum 2^-298. A 48-bit product shifted
# to its 8-bit bin can occupy at most seven adjacent bins.
const _MVM_LAYER_BIN_BITS = 8
const _MVM_LAYER_BIN_MASK = 0x000000ff
const _MVM_LAYER_SQUARE_QUANTUM = 298
const _MVM_LAYER_SQUARE_DIGITS = 7
const _MVM_LAYER_BIN_COUNT = fld(2 * (254 - 1), _MVM_LAYER_BIN_BITS) + _MVM_LAYER_SQUARE_DIGITS
const _MVM_LAYER_RECEIPT_LENGTH = 8 * _MVM_LAYER_BIN_COUNT

_mvm_layer_config(cfg) = get(cfg, :conductive_layer, nothing)

function _mvm_layer_bin_headroom(nodes)
    # A lane holds at most two field components with at most 'nodes' squares
    # per component. Each square supplies at most one digit to that lane.
    bound = Int128(2) * nodes * _MVM_LAYER_BIN_MASK
    0 < bound <= typemax(UInt32) ||
        throw(ArgumentError("$_MVM_CONTEXT conductive energy bins exceed UInt32 headroom"))
    return UInt32(bound)
end

function _mvm_layer_configuration(grid, dt, options)
    options === nothing && return nothing
    options isa NamedTuple &&
        haskey(options, :cells) &&
        haskey(options, :peak_rate) &&
        all(name -> name in (:cells, :peak_rate, :profile), keys(options)) ||
        throw(ArgumentError("$_MVM_CONTEXT conductive_layer requires cells and peak_rate"))
    profile = get(options, :profile, :quadratic)
    _, cells, peak_rate =
        _MES._yee_layer_config(grid, dt, options.cells, options.peak_rate, profile)
    all(iszero, only(cells)) && return nothing
    _mvm_layer_bin_headroom(only(grid.n) + 1)
    return (
        cells = cells,
        peak_rate = peak_rate,
        profile = profile,
        damping = :rounded_cayley_symmetric_half_steps_v1,
        ledger = :binary32_square_exact_device_integer_bins_v1,
    )
end

function _mvm_layer_host_factors(cfg)
    layer = _mvm_layer_config(cfg)
    grid = _MES.YeeGrid(cfg.n, cfg.L; boundaries = (:pec,))
    Q = _MES._exact_rational
    hquarter = Q(cfg.dt) / 4
    low, high = only(layer.cells)
    pairs = map((true, false)) do nodal
        count = only(cfg.n) + Int(nodal)
        represented = fill(1.0f0, count)
        error = zero(_MVMLayerQ)
        rounded_product = false
        # On both coordinate sets each active side occupies exactly its
        # layer width in the sampled vector. The rest are exact identities.
        for interval in (1:low, (count-high+1):count), i in interval
            r = _MES._yee_layer_axis_value(
                grid,
                layer.cells,
                layer.peak_rate,
                layer.profile,
                hquarter,
                1,
                nodal,
                i,
            )
            ideal = (1 - r) / (1 + r)
            f = _MES._from_exact(Float32, ideal)
            _mes_supported(f) && 0.0f0 < f <= 1.0f0 || throw(
                ArgumentError("$_MVM_CONTEXT conductive coefficient exceeds native range"),
            )
            represented[i] = f
            error = max(error, abs(Q(f) - ideal))
            rounded_product |= !isone(f)
        end
        rounding = rounded_product ? Q(eps(Float32)) / 2 : zero(_MVMLayerQ)
        return (represented, error, rounding)
    end
    return map(first, pairs), map(p -> p[2], pairs), map(last, pairs)
end

function _mvm_allocate_layer(cfg)
    _mvm_layer_config(cfg) === nothing && return nothing
    n, nodes = only(cfg.n), _mvm_nodes(cfg)
    factors, error, rounding = _mvm_layer_host_factors(cfg)
    return _MetalVacuumConductiveLayer(
        map(_mes_upload, factors),
        error,
        rounding,
        _mvm_fields(n, nodes),
        _mvm_fields(n, nodes),
        _MESFlag(undef, _MVM_LAYER_RECEIPT_LENGTH),
        Vector{UInt32}(undef, _MVM_LAYER_RECEIPT_LENGTH),
        _mvm_fields(n, nodes),
        nothing,
    )
end

_mvm_layer_arrays(::Nothing) = ()
_mvm_layer_arrays(layer::_MetalVacuumConductiveLayer) = (
    layer.factors...,
    _mvm_arrays(layer.predamped)...,
    _mvm_arrays(layer.middle)...,
    _mvm_arrays(layer.opening)...,
    layer.bins,
)

_mvm_layer_storage(::Nothing, st) = nothing
function _mvm_layer_storage(layer::_MetalVacuumConductiveLayer, st)
    cfg, dev = st.configuration, st.device
    n, nodes = only(cfg.n), _mvm_nodes(cfg)
    _mvm_pec(cfg) && _mvm_layer_config(cfg) !== nothing ||
        throw(ArgumentError("$_MVM_CONTEXT conductive layer requires its bound PEC profile"))
    _mes_storage_leaf(layer.factors[1], nodes, dev; owner = _MVM_CONTEXT)
    _mes_storage_leaf(layer.factors[2], n, dev; owner = _MVM_CONTEXT)
    for f in (layer.predamped, layer.middle, layer.opening)
        foreach(a -> _mes_storage_leaf(a, nodes, dev; owner = _MVM_CONTEXT), f.E)
        foreach(a -> _mes_storage_leaf(a, n, dev; owner = _MVM_CONTEXT), f.B)
    end
    _mes_storage_leaf(layer.bins, _MVM_LAYER_RECEIPT_LENGTH, dev; owner = _MVM_CONTEXT)
    length(layer.receipt) == _MVM_LAYER_RECEIPT_LENGTH ||
        throw(DimensionMismatch("$_MVM_CONTEXT conductive receipt dimensions differ"))
    return nothing
end

function _mvm_check_layer_factors(st)
    layer = st.layer
    factors, error, rounding = _mvm_layer_host_factors(st.configuration)
    isequal(map(Array, layer.factors), factors) &&
        isequal(layer.coefficient_error, error) &&
        isequal(layer.multiplication_error, rounding) ||
        throw(ArgumentError("$_MVM_CONTEXT conductive coefficients differ from the bound profile"))
    return nothing
end

function _mvm_layer_empty(energy, driven = false)
    z = zero(_MVMLayerQ)
    phase = (
        initial_energy = energy,
        opening_energy = energy,
        current_energy = energy,
        last_losses = (z, z),
        total_loss = z,
        last_vacuum_defect = z,
        total_vacuum_defect = z,
        last_materialization_bounds = (z, z),
        total_materialization_bounds = (z, z),
    )
    return driven ? merge(phase, (last_source_work = z, total_source_work = z)) : phase
end

function _mvm_validate_layer_phase(phase, step, current; opening = nothing, driven = false)
    (driven ? phase isa _MVMDrivenLayerPhase : phase isa _MVMLayerPhase) ||
        throw(ArgumentError("$_MVM_CONTEXT conductive field ledger is missing"))
    p = phase
    last_work = get(p, :last_source_work, zero(_MVMLayerQ))
    total_work = get(p, :total_source_work, zero(_MVMLayerQ))
    all(
            isfinite,
            (
                p.initial_energy,
                p.opening_energy,
                p.current_energy,
                p.last_losses...,
                p.total_loss,
                p.last_vacuum_defect,
                p.total_vacuum_defect,
                p.last_materialization_bounds...,
                p.total_materialization_bounds...,
                last_work,
                total_work,
            ),
        ) &&
        0 <= p.initial_energy &&
        0 <= p.opening_energy &&
        0 <= current == p.current_energy &&
        (opening === nothing || opening == p.opening_energy) ||
        throw(ArgumentError("$_MVM_CONTEXT conductive field energy phase differs"))
    last = sum(p.last_losses)
    all(>=(0), p.last_losses) &&
        last <= p.total_loss &&
        all(i -> 0 <= p.last_materialization_bounds[i] <= p.total_materialization_bounds[i], 1:2) &&
        current + last + last_work - p.opening_energy == p.last_vacuum_defect &&
        current + p.total_loss + total_work - p.initial_energy == p.total_vacuum_defect ||
        throw(ArgumentError("$_MVM_CONTEXT signed conductive field ledger does not close"))
    if iszero(step)
        isequal(p, _mvm_layer_empty(current, driven)) ||
            throw(ArgumentError("$_MVM_CONTEXT unadvanced conductive ledger must be empty"))
    elseif step == 1
        p.initial_energy == p.opening_energy &&
            p.total_loss == last &&
            total_work == last_work &&
            p.total_vacuum_defect == p.last_vacuum_defect &&
            p.total_materialization_bounds == p.last_materialization_bounds ||
            throw(ArgumentError("$_MVM_CONTEXT first conductive step ledger differs"))
    end
    return nothing
end

@inline function _mvm_layer_product_bins!(flag, bins, base, bound, xbits, ybits)
    (iszero(xbits) || iszero(ybits)) && return nothing
    code = ((xbits >> 23) % Int) + ((ybits >> 23) % Int) - 2
    index, shift = divrem(code, _MVM_LAYER_BIN_BITS)
    x = UInt64((xbits & 0x007fffff) | 0x00800000)
    y = UInt64((ybits & 0x007fffff) | 0x00800000)
    product = x * y
    if index < 0 ||
       index + _MVM_LAYER_SQUARE_DIGITS > _MVM_LAYER_BIN_COUNT ||
       product > (typemax(UInt64) >> shift)
        _mes_mark!(flag)
        return nothing
    end
    aligned = product << shift
    for k = 1:_MVM_LAYER_SQUARE_DIGITS
        digit = (aligned % UInt32) & _MVM_LAYER_BIN_MASK
        if !iszero(digit)
            previous = Metal.atomic_fetch_add_explicit(pointer(bins, base + index + k), digit)
            previous <= bound - digit || _mes_mark!(flag)
        end
        aligned >>= _MVM_LAYER_BIN_BITS
    end
    iszero(aligned) || _mes_mark!(flag)
    return nothing
end

@inline function _mvm_layer_square_bins!(flag, bins, base, bound, x)
    bits = _mes_bits(x)
    return _mvm_layer_product_bins!(flag, bins, base, bound, bits, bits)
end

function _mvm_layer_tally!(flag, nodes, bins, stages, bound)
    i = _mes_index()
    if i <= nodes && !_mes_failed(flag)
        @inbounds for j in eachindex(stages)
            f = stages[j]
            electric = 2 * (j - 1) * _MVM_LAYER_BIN_COUNT
            magnetic = electric + _MVM_LAYER_BIN_COUNT
            for c = 1:2
                e = f[c][i]
                if _mes_supported(e)
                    _mvm_layer_square_bins!(flag, bins, electric, bound, e)
                else
                    _mes_mark!(flag)
                end
                if i < nodes
                    b = f[c+2][i]
                    if _mes_supported(b)
                        _mvm_layer_square_bins!(flag, bins, magnetic, bound, b)
                    else
                        _mes_mark!(flag)
                    end
                end
            end
        end
    end
    return nothing
end

function _mvm_layer_decode_sum(receipt, slot, bound)
    total = BigInt(0)
    base = (slot - 1) * _MVM_LAYER_BIN_COUNT
    for i = (base+_MVM_LAYER_BIN_COUNT):-1:(base+1)
        digit = receipt[i]
        digit <= bound ||
            throw(ArgumentError("$_MVM_CONTEXT conductive energy receipt exceeds its bin bound"))
        total = (total << _MVM_LAYER_BIN_BITS) + digit
    end
    return total // (BigInt(1) << _MVM_LAYER_SQUARE_QUANTUM)
end

function _mvm_layer_energies(st, fields)
    layer, cfg = st.layer, st.configuration
    nodes = _mvm_nodes(cfg)
    bound = _mvm_layer_bin_headroom(nodes)
    fill!(layer.bins, UInt32(0))
    _mes_launch!(st, _mvm_layer_tally!, nodes, layer.bins, map(_mvm_arrays, fields), bound)
    _mes_ready!(st, "conductive field stages or energy receipt"; owner = _MVM_CONTEXT)
    copyto!(layer.receipt, layer.bins)
    Q = _MES._exact_rational
    metric = Q(only(cfg.dx)) / 2
    magnetic_metric = metric * Q(cfg.c)^2
    return ntuple(length(fields)) do i
        (
            metric * _mvm_layer_decode_sum(layer.receipt, 2i - 1, bound),
            magnetic_metric * _mvm_layer_decode_sum(layer.receipt, 2i, bound),
        )
    end
end

function _mvm_layer_host_energy(cfg, fields)
    Q = _MES._exact_rational
    electric = _MES._field_square_sum_exact(fields.E)
    magnetic = _MES._field_square_sum_exact(fields.B)
    return Q(only(cfg.dx)) * (electric + Q(cfg.c)^2 * magnetic) / 2
end

function _mvm_layer_damping!(flag, nodes, out, source, factors)
    i = _mes_index()
    if i <= nodes && !_mes_failed(flag)
        @inbounds for c = 1:4
            if c <= 2 || i < nodes
                factor = factors[c <= 2 ? 1 : 2][i]
                old = source[c][i]
                value, supported = if isone(factor) || _mes_zero(old)
                    old, true
                else
                    _mes_mul(factor, old)
                end
                supported &&
                    _mes_supported(old) &&
                    _mes_supported(factor) &&
                    0.0f0 < factor <= 1.0f0 &&
                    abs(value) <= abs(old) || _mes_mark!(flag)
                out[c][i] = value
            end
        end
    end
    return nothing
end

function _mvm_layer_half!(st, out, source)
    _mes_launch!(
        st,
        _mvm_layer_damping!,
        _mvm_nodes(st.configuration),
        _mvm_arrays(out),
        _mvm_arrays(source),
        st.layer.factors,
    )
    return nothing
end

function _mvm_layer_transition!(st, opening, final, impulse = nothing)
    layer = st.layer
    before, middle = layer.predamped, layer.middle
    _mes_launch!(st, _mvm_pec_trace!, 1, opening.E, _mvm_nodes(st.configuration))
    _mvm_layer_half!(st, before, opening)
    _mvm_field_step!(st, before, middle, impulse)
    _mvm_layer_half!(st, final, middle)
    energies = _mvm_layer_energies(st, (opening, before, middle, final))
    h0, h1, h2, h3 = map(sum, energies)
    losses = (h0 - h1, h2 - h3)
    all(>=(0), losses) || throw(ArgumentError("$_MVM_CONTEXT damping must remove energy"))
    # Both ideal and materialized magnitudes lie between zero and the input
    # magnitude. The squared-output error is bounded by twice the input
    # square times factor error or relative rounding error of the product.
    damped_input = map(+, energies[1], energies[3])
    bound(errors) = 2 * sum(i -> errors[i] * damped_input[i], 1:2)
    measured = (
        opening_energy = h0,
        current_energy = h3,
        last_losses = losses,
        last_vacuum_defect = h2 - h1,
        last_materialization_bounds = (
            bound(layer.coefficient_error),
            bound(layer.multiplication_error),
        ),
    )
    st.current === nothing && return measured
    work =
        impulse === nothing ? zero(_MVMLayerQ) :
        _mvm_current_work!(st.current, st, impulse, before.E, middle.E)
    return merge(
        measured,
        (last_vacuum_defect = measured.last_vacuum_defect + work, last_source_work = work),
    )
end

_mvm_initialize_layer!(::Nothing, st) = nothing
function _mvm_initialize_layer!(layer::_MetalVacuumConductiveLayer, st)
    energy = sum(only(_mvm_layer_energies(st, (st.fields,))))
    foreach(copyto!, _mvm_arrays(layer.opening), _mvm_arrays(st.fields))
    _mes_ready!(st, "conductive opening fields"; owner = _MVM_CONTEXT)
    layer.phase = _mvm_layer_empty(energy, st.current !== nothing)
    return nothing
end

function _mvm_candidate_step!(::Nothing, st, step, ::Nothing)
    _mvm_field_step!(st, st.fields, st.candidate)
    _mes_ready!(st, "Yee stages"; owner = _MVM_CONTEXT)
    return nothing
end

function _mvm_candidate_step!(layer::_MetalVacuumConductiveLayer, st, step, impulse)
    measured = _mvm_layer_transition!(st, st.fields, st.candidate, impulse)
    opening = measured.opening_energy
    previous = layer.phase
    driven = st.current !== nothing
    _mvm_validate_layer_phase(previous, st.step, opening; driven)
    next = merge(
        previous,
        measured,
        (
            total_loss = previous.total_loss + sum(measured.last_losses),
            total_vacuum_defect = previous.total_vacuum_defect + measured.last_vacuum_defect,
            total_materialization_bounds = map(
                +,
                previous.total_materialization_bounds,
                measured.last_materialization_bounds,
            ),
        ),
    )
    if driven
        next = merge(
            next,
            (total_source_work = previous.total_source_work + measured.last_source_work,),
        )
    end
    _mvm_validate_layer_phase(next, step, measured.current_energy; opening, driven)
    return next
end

function _mvm_publish_fields!(::Nothing, st, ::Nothing)
    st.fields, st.candidate = st.candidate, st.fields
    return nothing
end

function _mvm_publish_fields!(
    layer::_MetalVacuumConductiveLayer,
    st,
    phase::Union{_MVMLayerPhase,_MVMDrivenLayerPhase},
)
    st.fields, st.candidate, layer.opening = st.candidate, layer.opening, st.fields
    layer.phase = phase
    return nothing
end
