mutable struct _IonizingESCellMaxwellTransport
    before::Vector{_IonizingESMaxwellDebit}
    total_debit::Vector{_IonizingESMaxwellDebit}

    function _IonizingESCellMaxwellTransport(
        before::Vector{_IonizingESMaxwellDebit},
        total_debit::Vector{_IonizingESMaxwellDebit},
    )
        return new(before, total_debit)
    end
end

function _ionizing_es_cell_maxwell_transport(initial, policy)
    policy === nothing && return nothing
    policy === :ballistic_moments ||
        throw(ArgumentError("neutral_cell_bath_transport must be :ballistic_moments"))
    return _IonizingESCellMaxwellTransport(
        copy(initial),
        fill(_ionizing_es_maxwell_zero_debit(), length(initial)),
    )
end

# Periodic projection of one uniform cell parcel with displacement measured
# on the exact n/L cell lattice used by the ionization donor selector.
function _ionizing_es_deposit_cell_maxwell_packet!(
    stock,
    index,
    shape::NTuple{D,Int},
    interval_scale,
    velocity,
    packet,
) where {D}
    iszero(packet.mass) && return nothing
    shift = ntuple(Val(D)) do d
        shape[d] == 1 && return 1, zero(_IonizingESQ)
        displacement = interval_scale[d] * velocity[d]
        integral = floor(BigInt, displacement)
        first = Int(mod(index[d] - 1 + integral, shape[d])) + 1
        return first, displacement - integral
    end
    corners = ntuple(d -> iszero(shift[d][2]) ? 1 : 2, Val(D))
    cells = LinearIndices(shape)
    for corner in CartesianIndices(corners)
        position = ntuple(Val(D)) do d
            first = shift[d][1]
            return corner[d] == 1 ? first : (first == shape[d] ? 1 : first + 1)
        end
        overlap = prod(d -> corner[d] == 1 ? 1 - shift[d][2] : shift[d][2], 1:D)
        j = cells[position...]
        part = isone(overlap) ? packet : _ionizing_es_scale_cell_maxwell_packet(overlap, packet)
        stock[j] = _ionizing_es_maxwell_combine(+, stock[j], part)
    end
    return nothing
end

_ionizing_es_scale_cell_maxwell_packet(factor, moments) = (
    mass = factor * moments.mass,
    energy = factor * moments.energy,
    momentum = map(p -> factor * p, moments.momentum),
)

function _ionizing_es_stream_cell_maxwell!(stock, row, index, shape, interval_scale, moving_axes)
    moments = row.moments
    iszero(moments.mass) && return nothing
    m = moments.mass
    Q = _exact_rational
    drift = map(Q, row.drift)
    if iszero(row.thermal)
        return _ionizing_es_deposit_cell_maxwell_packet!(
            stock,
            index,
            shape,
            interval_scale,
            drift,
            moments,
        )
    end
    internal = moments.energy - sum(abs2, moments.momentum) / (2m)
    thermal = Q(row.thermal)
    if 3 * m * thermal^2 > 2 * internal
        thermal = Q(prevfloat(row.thermal))
    end
    if iszero(thermal)
        return _ionizing_es_deposit_cell_maxwell_packet!(
            stock,
            index,
            shape,
            interval_scale,
            drift,
            moments,
        )
    end

    # Fixed binary mass fractions and a represented advective drift keep the
    # exact ledger from accumulating divisions by evolving cell mass. Subtract
    # the resolved kinetic variance before splitting the remaining moments.
    offset = 2 * thermal
    fraction = one(_IonizingESQ) / 8
    resolved = length(moving_axes) * fraction * m * offset^2
    0 <= resolved <= internal || throw(
        ArgumentError("cell Maxwellian transport variance exceeds its neutral internal energy"),
    )
    base = merge(moments, (energy = moments.energy - resolved,))
    center = _ionizing_es_scale_cell_maxwell_packet(1 - 2 * length(moving_axes) * fraction, base)
    _ionizing_es_deposit_cell_maxwell_packet!(stock, index, shape, interval_scale, drift, center)
    side = _ionizing_es_scale_cell_maxwell_packet(fraction, base)
    side_energy = side.energy + side.mass * offset^2 / 2
    for d in moving_axes, sign in (-1, 1)
        shift = sign * offset
        velocity = Base.setindex(drift, drift[d] + shift, d)
        packet = (
            mass = side.mass,
            energy = side_energy + shift * side.momentum[d],
            momentum = Base.setindex(side.momentum, side.momentum[d] + side.mass * shift, d),
        )
        _ionizing_es_deposit_cell_maxwell_packet!(
            stock,
            index,
            shape,
            interval_scale,
            velocity,
            packet,
        )
    end
    return nothing
end

function _ionizing_es_translate_cell_maxwell(g::FourierGrid{D,T}, opening, dt) where {D,T}
    shape = g.n
    moving_axes = [d for d = 1:D if shape[d] > 1]
    (iszero(dt) || isempty(moving_axes)) && return copy(opening)
    duration = _exact_rational(dt)
    interval_scale = map((cells, period) -> duration * cells / _exact_rational(period), shape, g.L)
    stock = fill(_ionizing_es_maxwell_zero_debit(), length(opening))
    for (row, index) in zip(opening, CartesianIndices(shape))
        _ionizing_es_stream_cell_maxwell!(stock, row, index, shape, interval_scale, moving_axes)
    end
    _ionizing_es_cell_maxwell_total(stock) ==
    _ionizing_es_cell_maxwell_total(row.moments for row in opening) ||
        throw(ArgumentError("periodic cell Maxwellian transport must preserve the total moments"))
    return [_ionizing_es_cell_maxwell_state(T, row) for row in stock]
end

function _ionizing_es_cell_maxwell_transport_diagnostics(st, bath, transport)
    before = transport.before
    zero_debit = _ionizing_es_maxwell_zero_debit()
    after = [
        _ionizing_es_maxwell_combine(+, row.moments, get(bath.last_debit, j, zero_debit)) for
        (j, row) in enumerate(bath.remaining)
    ]
    thermal(row) =
        _ionizing_es_maxwell_realizable(row.mass, row.momentum, row.energy).thermal_energy
    changes = map((new, old) -> _ionizing_es_maxwell_combine(-, new, old), after, before)
    return (
        policy = :ballistic_moments,
        dt = st.inner.last_dt[],
        before = _ionizing_es_cell_maxwell_total(before),
        after = _ionizing_es_cell_maxwell_total(after),
        per_cell = changes,
        thermal_change = sum(thermal, after) - sum(thermal, before),
    )
end
