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

# Bulk velocity of a warm cell to the nearest point of a binary grid. The
# spacing follows the rms lab speed, so a component that decays toward zero
# does not refine the grid.
function _ionizing_es_cell_maxwell_grid_velocity(stock)
    speed_squared = 2 * stock.energy / stock.mass
    binade =
        ndigits(numerator(speed_squared); base = 2) - ndigits(denominator(speed_squared); base = 2)
    power = _IONIZING_ES_STOCK_BITS - 1 - fld(binade, 2)
    return map(stock.momentum) do component
        scaled = _exact_binary_scale(component / stock.mass, power)
        nearest = div(numerator(scaled), denominator(scaled), RoundNearest)
        return _exact_binary_scale(nearest, -power)
    end
end

# Rounded moments of a populated cell with exact internal energy `internal`.
# The mass and internal energy round down, so the result is physical. An
# exactly cold cell keeps its exact velocity and stays cold.
function _ionizing_es_round_cell_maxwell(stock, internal)
    mass = _ionizing_es_round_down(stock.mass)
    velocity = if iszero(internal)
        map(p -> p / stock.mass, stock.momentum)
    else
        _ionizing_es_cell_maxwell_grid_velocity(stock)
    end
    return (
        mass = mass,
        energy = mass * sum(abs2, velocity) / 2 + _ionizing_es_round_down(internal),
        momentum = map(u -> mass * u, velocity),
    )
end

# Cells that take the rounding remainder of every populated cell. The warmest
# cell takes all of it. Without a warm cell, unequal drifts have not mixed and
# the heaviest cell of each drift takes that drift's remainder, staying cold.
function _ionizing_es_cell_maxwell_carriers(stock, internal)
    warmest = argmax(internal)
    internal[warmest] > 0 && return fill(warmest, length(stock))
    heaviest = Dict{NTuple{3,_IonizingESQ},Int}()
    carriers = collect(eachindex(stock))
    populated = [j for j in eachindex(stock) if stock[j].mass > 0]
    drifts = [map(p -> p / stock[j].mass, stock[j].momentum) for j in populated]
    for (j, drift) in zip(populated, drifts)
        k = get!(heaviest, drift, j)
        stock[k].mass < stock[j].mass && (heaviest[drift] = j)
    end
    for (j, drift) in zip(populated, drifts)
        carriers[j] = heaviest[drift]
    end
    return carriers
end

# Round the streamed moments cell by cell and give the exact remainder to the
# carrier cells. The total is conserved and has the fixed denominators of the
# inputs, so the carriers stay bounded along with the rounded cells. A carrier
# that would become unphysical or change between cold and warm keeps this
# interval's unrounded moments in every cell. The next accepted interval rounds
# them again.
function _ionizing_es_bound_cell_maxwell(stock)
    internal = map(stock) do row
        return _ionizing_es_maxwell_realizable(row.mass, row.momentum, row.energy).thermal_energy
    end
    carriers = _ionizing_es_cell_maxwell_carriers(stock, internal)
    bounded = copy(stock)
    for j in eachindex(stock)
        k = carriers[j]
        (j == k || iszero(stock[j].mass)) && continue
        bounded[j] = _ionizing_es_round_cell_maxwell(stock[j], internal[j])
        remainder = _ionizing_es_maxwell_combine(-, stock[j], bounded[j])
        bounded[k] = _ionizing_es_maxwell_combine(+, bounded[k], remainder)
    end
    physical = all(unique(carriers)) do k
        row = bounded[k]
        warm = sum(abs2, row.momentum) < 2 * row.mass * row.energy
        return _ionizing_es_maxwell_in_cone(row) && warm == (internal[k] > 0)
    end
    return physical ? bounded : stock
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
    stock = _ionizing_es_bound_cell_maxwell(stock)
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
