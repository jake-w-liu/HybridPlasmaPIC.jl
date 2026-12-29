# Exact products of normal binary64 values have a common quantum 2^-2148.
# An aligned 106-bit significand can touch six adjacent 24-bit bins.
const _CYV_BIN_BITS = 24
const _CYV_BIN_MASK = (one(UInt64) << _CYV_BIN_BITS) - one(UInt64)
const _CYV_SQUARE_QUANTUM = 2148
const _CYV_BIN_COUNT = fld(2 * (2046 - 1), _CYV_BIN_BITS) + 6
const _CYV_LAYER_RECEIPT_LENGTH = 8 * _CYV_BIN_COUNT

_cyv_layer_config(cfg) = get(cfg, :conductive_layer, nothing)

function _cyv_layer_configuration(grid, dt, options)
    options === nothing && return nothing
    options isa NamedTuple &&
        haskey(options, :cells) &&
        haskey(options, :peak_rate) &&
        all(name -> name in (:cells, :peak_rate, :profile), keys(options)) ||
        throw(ArgumentError("$_CYV_CONTEXT conductive_layer requires cells and peak_rate"))
    profile = get(options, :profile, :quadratic)
    _, cells, peak_rate = _CH._yee_layer_config(grid, dt, options.cells, options.peak_rate, profile)
    all(iszero, only(cells)) && return nothing
    _cyv_bin_headroom(only(grid.n) + 1)
    return (
        cells = cells,
        peak_rate = peak_rate,
        profile = profile,
        damping = :rounded_cayley_symmetric_half_steps_v1,
        ledger = :binary64_square_exact_device_integer_bins_v1,
    )
end

function _cyv_bin_headroom(nodes, terms = 2)
    # Each square or work-product term supplies at most one unsigned 24-bit
    # digit per bin. Bound each metric and sign bucket independently.
    bound = Int128(terms) * Int128(nodes) * Int128(_CYV_BIN_MASK)
    0 < bound <= typemax(Int64) ||
        throw(ArgumentError("$_CYV_CONTEXT energy bins exceed Int64 headroom"))
    return Int64(bound)
end

function _cyv_layer_host_factors(cfg)
    layer = _cyv_layer_config(cfg)
    grid = _CH.YeeGrid(cfg.n, cfg.L; boundaries = (:pec,))
    rates =
        only(_CH._yee_layer_axis_cache(grid, cfg.dt, layer.cells, layer.peak_rate, layer.profile))
    Q = _CH._exact_rational
    pairs = map(rates) do table
        represented = Vector{Float64}(undef, length(table))
        error = zero(_CYVLayerQ)
        for i in eachindex(table)
            r = table[i]
            ideal = (1 - r) / (1 + r)
            f = _CH._from_exact(Float64, ideal)
            _ch_supported(f) && 0.0 < f <= 1.0 ||
                throw(ArgumentError("$_CYV_CONTEXT layer coefficient exceeds native range"))
            represented[i] = f
            error = max(error, abs(Q(f) - ideal))
        end
        rounding = all(isone, represented) ? zero(_CYVLayerQ) : Q(eps(Float64)) / 2
        return (represented, error, rounding)
    end
    return map(first, pairs), map(p -> p[2], pairs), map(last, pairs)
end

function _cyv_allocate_layer(cfg)
    _cyv_layer_config(cfg) === nothing && return nothing
    n, nodes = only(cfg.n), _cyv_nodes(cfg)
    factors, error, rounding = _cyv_layer_host_factors(cfg)
    return _CUDAVacuumConductiveLayer(
        map(_ch_device_vector, factors),
        error,
        rounding,
        _cyv_fields(n, nodes),
        _cyv_fields(n, nodes),
        _CHStatus(undef, _CYV_LAYER_RECEIPT_LENGTH),
        Vector{Int64}(undef, _CYV_LAYER_RECEIPT_LENGTH),
        _cyv_fields(n, nodes),
        nothing,
    )
end

_cyv_layer_arrays(::Nothing) = ()
_cyv_layer_arrays(layer::_CUDAVacuumConductiveLayer) = (
    layer.factors...,
    _cyv_arrays(layer.predamped)...,
    _cyv_arrays(layer.middle)...,
    _cyv_arrays(layer.opening)...,
    layer.bins,
)

_cyv_layer_storage(::Nothing, st) = nothing
function _cyv_layer_storage(layer::_CUDAVacuumConductiveLayer, st)
    n, nodes = only(st.configuration.n), _cyv_nodes(st.configuration)
    cfg = st.configuration
    _cyv_pec(cfg) && _cyv_layer_config(cfg) !== nothing ||
        throw(ArgumentError("$_CYV_CONTEXT conductive layer requires its bound PEC profile"))
    _ch_leaf(layer.factors[1], nodes, st.context, st.device)
    _ch_leaf(layer.factors[2], n, st.context, st.device)
    for f in (layer.predamped, layer.middle, layer.opening)
        foreach(a -> _ch_leaf(a, nodes, st.context, st.device), f.E)
        foreach(a -> _ch_leaf(a, n, st.context, st.device), f.B)
    end
    _ch_leaf(layer.bins, _CYV_LAYER_RECEIPT_LENGTH, st.context, st.device)
    length(layer.receipt) == _CYV_LAYER_RECEIPT_LENGTH ||
        throw(DimensionMismatch("$_CYV_CONTEXT energy receipt dimensions differ"))
    return nothing
end

function _cyv_check_layer_factors(st)
    layer = st.layer
    factors, error, rounding = _cyv_layer_host_factors(st.configuration)
    isequal(map(Array, layer.factors), factors) &&
        isequal(layer.coefficient_error, error) &&
        isequal(layer.multiplication_error, rounding) ||
        throw(ArgumentError("$_CYV_CONTEXT resident factors differ from the configured layer"))
    return nothing
end

function _cyv_layer_empty(energy, driven = false)
    z = zero(_CYVLayerQ)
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

function _cyv_validate_layer_phase(phase, step, current; opening = nothing, driven = false)
    (driven ? phase isa _CYVDrivenLayerPhase : phase isa _CYVLayerPhase) ||
        throw(ArgumentError("$_CYV_CONTEXT conductive field ledger is missing"))
    p = phase
    last_work = get(p, :last_source_work, zero(_CYVLayerQ))
    total_work = get(p, :total_source_work, zero(_CYVLayerQ))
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
        throw(ArgumentError("$_CYV_CONTEXT conductive field energy phase differs"))
    last = sum(p.last_losses)
    all(>=(0), p.last_losses) &&
        last <= p.total_loss &&
        all(i -> 0 <= p.last_materialization_bounds[i] <= p.total_materialization_bounds[i], 1:2) &&
        current + last + last_work - p.opening_energy == p.last_vacuum_defect &&
        current + p.total_loss + total_work - p.initial_energy == p.total_vacuum_defect ||
        throw(ArgumentError("$_CYV_CONTEXT signed conductive field ledger does not close"))
    if step == 0
        isequal(p, _cyv_layer_empty(current, driven)) ||
            throw(ArgumentError("$_CYV_CONTEXT unadvanced conductive ledger must be empty"))
    elseif step == 1
        p.initial_energy == p.opening_energy &&
            p.total_loss == last &&
            p.total_vacuum_defect == p.last_vacuum_defect &&
            total_work == last_work &&
            p.total_materialization_bounds == p.last_materialization_bounds ||
            throw(ArgumentError("$_CYV_CONTEXT first conductive step ledger differs"))
    end
    return nothing
end

@inline function _cyv_layer_product_bins!(bins, base, xbits, ybits)
    (iszero(xbits) || iszero(ybits)) && return nothing
    code = ((xbits >> 52) % Int) + ((ybits >> 52) % Int) - 2
    index, shift = divrem(code, _CYV_BIN_BITS)
    x = (xbits & 0x000fffffffffffff) | 0x0010000000000000
    y = (ybits & 0x000fffffffffffff) | 0x0010000000000000
    lo_x, hi_x = x & 0x00000000ffffffff, x >> 32
    lo_y, hi_y = y & 0x00000000ffffffff, y >> 32
    # Each significand has at most 53 bits. The low-limb addition wraps,
    # and the two cross terms occupy at most 54 bits before the carry.
    low_product = lo_x * lo_y
    cross = hi_x * lo_y + hi_y * lo_x
    low = low_product + (cross << 32)
    high = hi_x * hi_y + (cross >> 32) + UInt64(low < low_product)
    chunks = (
        low & _CYV_BIN_MASK,
        (low >> 24) & _CYV_BIN_MASK,
        ((low >> 48) | (high << 16)) & _CYV_BIN_MASK,
        (high >> 8) & _CYV_BIN_MASK,
        high >> 32,
    )
    carry = zero(UInt64)
    for k = 1:5
        aligned = (chunks[k] << shift) | carry
        digit = aligned & _CYV_BIN_MASK
        iszero(digit) || CUDA.atomic_add!(pointer(bins, base + index + k), Int64(digit))
        carry = aligned >> _CYV_BIN_BITS
    end
    iszero(carry) || CUDA.atomic_add!(pointer(bins, base + index + 6), Int64(carry))
    return nothing
end

@inline function _cyv_layer_square_bins!(bins, base, x)
    bits = reinterpret(UInt64, x) & 0x7fffffffffffffff
    return _cyv_layer_product_bins!(bins, base, bits, bits)
end

function _cyv_layer_tally!(status, bins, stages, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds for j in eachindex(stages)
            f = stages[j]
            electric = 2 * (j - 1) * _CYV_BIN_COUNT
            magnetic = electric + _CYV_BIN_COUNT
            for c = 1:2
                a = f[c][i]
                if _ch_supported(a)
                    _cyv_layer_square_bins!(bins, electric, a)
                else
                    _ch_flag!(status, 2, i, c)
                end
                if i < nodes
                    b = f[c+2][i]
                    if _ch_supported(b)
                        _cyv_layer_square_bins!(bins, magnetic, b)
                    else
                        _ch_flag!(status, 2, i, c + 2)
                    end
                end
            end
        end
    end
    return nothing
end

function _cyv_decode_binary_sum(receipt, slot, bound)
    # Grid-wide digits can exceed one bin's radix and a Windows C long.
    # Accumulate only occupied powers, keeping the full signed 64-bit digit.
    total, scratch = _CH._DyadicSum(), BigInt(0)
    base = (slot - 1) * _CYV_BIN_COUNT
    for j = 0:(_CYV_BIN_COUNT-1)
        digit = receipt[base+j+1]
        0 <= digit <= bound ||
            throw(ArgumentError("$_CYV_CONTEXT integer energy receipt exceeds its bin bound"))
        iszero(digit) && continue
        power = j * _CYV_BIN_BITS - _CYV_SQUARE_QUANTUM
        _CH._dyadic_add!(total, _CH._set_int64!(scratch, digit), power)
    end
    return _CH._exact_rational(total)
end

function _cyv_layer_energies(st, fields)
    layer, cfg = st.layer, st.configuration
    nodes = _cyv_nodes(cfg)
    bound = _cyv_bin_headroom(nodes)
    fill!(layer.bins, Int64(0))
    _ch_launch!(
        st,
        "conductive layer energy receipt",
        _cyv_layer_tally!,
        nodes,
        layer.bins,
        map(_cyv_arrays, fields),
    )
    copyto!(layer.receipt, layer.bins)
    Q = _CH._exact_rational
    metric = Q(only(cfg.dx)) / 2
    magnetic_metric = metric * Q(cfg.c)^2
    return ntuple(length(fields)) do i
        (
            metric * _cyv_decode_binary_sum(layer.receipt, 2i - 1, bound),
            magnetic_metric * _cyv_decode_binary_sum(layer.receipt, 2i, bound),
        )
    end
end

function _cyv_layer_host_energy(cfg, fields)
    Q = _CH._exact_rational
    electric = _CH._field_square_sum_exact(fields.E)
    magnetic = _CH._field_square_sum_exact(fields.B)
    return Q(only(cfg.dx)) * (electric + Q(cfg.c)^2 * magnetic) / 2
end

function _cyv_layer_damping!(status, out, source, factors, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds for c = 1:4
            if c <= 2 || i < nodes
                factor = factors[c <= 2 ? 1 : 2][i]
                old = source[c][i]
                value, supported = if isone(factor) || _ch_zero(old)
                    old, true
                else
                    _cye_product(factor, old)
                end
                supported && 0.0 < factor <= 1.0 && abs(value) <= abs(old) ||
                    _ch_flag!(status, 2, i, c)
                out[c][i] = value
            end
        end
    end
    return nothing
end

function _cyv_layer_half!(st, out, source)
    _ch_launch!(
        st,
        "conductive Cayley half step",
        _cyv_layer_damping!,
        _cyv_nodes(st.configuration),
        _cyv_arrays(out),
        _cyv_arrays(source),
        st.layer.factors,
    )
    return nothing
end

function _cyv_layer_transition!(st, opening, final, impulse = nothing)
    layer = st.layer
    before, middle = layer.predamped, layer.middle
    _cyv_layer_half!(st, before, opening)
    _cyv_field_step!(st, before, middle, impulse)
    _cyv_layer_half!(st, final, middle)
    energies = _cyv_layer_energies(st, (opening, before, middle, final))
    h0, h1, h2, h3 = map(sum, energies)
    losses = (h0 - h1, h2 - h3)
    all(>=(0), losses) || throw(ArgumentError("$_CYV_CONTEXT damping must remove energy"))
    # For any stored magnitude a, both the ideal and materialized outputs
    # lie in [0,a]. Their squared difference is bounded by twice a² times
    # the factor error or the relative product rounding error, respectively.
    damped_input = map(+, energies[1], energies[3])
    bound(errors) = 2 * sum(i -> errors[i] * damped_input[i], 1:2)
    materialization = (bound(layer.coefficient_error), bound(layer.multiplication_error))
    measured = (
        opening_energy = h0,
        current_energy = h3,
        last_losses = losses,
        last_vacuum_defect = h2 - h1,
        last_materialization_bounds = materialization,
    )
    st.current === nothing && return measured
    work =
        impulse === nothing ? zero(_CYVLayerQ) : _cyv_current_work!(st, impulse, before.E, middle.E)
    return merge(
        measured,
        (last_vacuum_defect = measured.last_vacuum_defect + work, last_source_work = work),
    )
end

_cyv_initialize_layer!(::Nothing, st) = nothing
function _cyv_initialize_layer!(layer::_CUDAVacuumConductiveLayer, st)
    energy = sum(only(_cyv_layer_energies(st, (st.fields,))))
    foreach(copyto!, _cyv_arrays(layer.opening), _cyv_arrays(st.fields))
    CUDA.synchronize(st.stream)
    layer.phase = _cyv_layer_empty(energy, st.current !== nothing)
    return nothing
end

_cyv_validate_layer_ready!(::Nothing, st) = nothing
function _cyv_validate_layer_ready!(layer::_CUDAVacuumConductiveLayer, st)
    energy = sum(only(_cyv_layer_energies(st, (st.fields,))))
    return _cyv_validate_layer_phase(layer.phase, st.step, energy; driven = st.current !== nothing)
end

function _cyv_candidate_step!(::Nothing, st, ::Nothing)
    _cyv_field_step!(st)
    return nothing
end

function _cyv_candidate_step!(layer::_CUDAVacuumConductiveLayer, st, impulse)
    measured = _cyv_layer_transition!(st, st.fields, st.candidate, impulse)
    opening = measured.opening_energy
    previous = layer.phase
    driven = st.current !== nothing
    _cyv_validate_layer_phase(previous, st.step, opening; driven)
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
    _cyv_validate_layer_phase(next, st.step + 1, measured.current_energy; opening, driven)
    return next
end

function _cyv_publish_fields!(::Nothing, st, ::Nothing)
    st.fields, st.candidate = st.candidate, st.fields
    return nothing
end

function _cyv_publish_fields!(
    layer::_CUDAVacuumConductiveLayer,
    st,
    phase::Union{_CYVLayerPhase,_CYVDrivenLayerPhase},
)
    st.fields, st.candidate, layer.opening = st.candidate, layer.opening, st.fields
    layer.phase = phase
    return nothing
end

function _cyv_layer_check_fields!(status, stored, replay, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds for c = 1:4
            if c <= 2 || i < nodes
                reinterpret(UInt64, stored[c][i]) == reinterpret(UInt64, replay[c][i]) ||
                    _ch_flag!(status, 2, i, c)
            end
        end
    end
    return nothing
end
