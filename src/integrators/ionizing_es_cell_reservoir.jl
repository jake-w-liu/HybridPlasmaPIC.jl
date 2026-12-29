const _IonizingESCellRate{T} = Union{Nothing,_IonizingESQ,_AntennaLinearEnvelope{T}}

# The opening stock includes the interval supply. The last and total ledgers
# hold exhaust withdrawals; the accepted clock determines supply directly.
const _IonizingESCellReservoirPhase{T} = @NamedTuple{
    opening_time::T,
    opening_elapsed::_IonizingESQ,
    elapsed::_IonizingESQ,
    opening::Vector{_IonizingESQ},
    last::Vector{_IonizingESQ},
    total::Vector{_IonizingESQ},
}

mutable struct _IonizingESCellTransport{T}
    const velocity::NTuple{3,T}
    opening::Vector{_IonizingESQ}
end

mutable struct _IonizingESCellReservoir{T}
    const transport::Union{Nothing,_IonizingESCellTransport{T}}
    const supply::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    const exhaust::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    const bound_supply::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    const bound_exhaust::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    phase::_IonizingESCellReservoirPhase{T}
end

function _ionizing_es_validate_rate(st, rate)
    rate isa _AntennaLinearEnvelope || return nothing
    _validate_linear_envelope(rate)
    # Particle components can be rebound after construction. Either a trial
    # drift or publication could then overwrite an otherwise valid schedule.
    for group in (st.species, _espic_collection(st.inner).staged), ps in group
        for a in (rate.times, rate.gains, rate.bound[1], rate.bound[2])
            _mightalias_particle_storage(a, ps, _particle_backing_mightalias) &&
                throw(ArgumentError("neutral schedules must not share particle storage"))
        end
    end
    return nothing
end

function _ionizing_es_validate_rates(st, rates, bound)
    rates === nothing && return nothing
    # A new rate at a cell would change the source even if that rate has a
    # perfectly consistent integral. Verify order before checking its cache.
    isequal(rates, bound) || throw(ArgumentError("ionizing ES cell rates changed"))
    for rate in rates
        _ionizing_es_validate_rate(st, rate)
    end
    return nothing
end

function _ionizing_es_cell_rates(g::FourierGrid{D,T}, spec, count, owner) where {D,T}
    spec === nothing && return nothing
    ordered = _ionizing_es_cell_values(g, spec, count, owner)
    rates = Vector{_IonizingESCellRate{T}}(undef, count)
    for (j, rate) in enumerate(ordered)
        rates[j] = _ionizing_es_nonnegative_rate(T, rate, owner)
    end
    return all(isnothing, rates) ? nothing : rates
end

function _ionizing_es_cell_transport(g::FourierGrid{D,T}, rows, spec) where {D,T}
    spec === nothing && return nothing
    spec === :ballistic_periodic ||
        throw(ArgumentError("neutral_cell_transport must be :ballistic_periodic or nothing"))
    velocity = first(rows).velocity
    all(row -> isequal(row.velocity, velocity), rows) ||
        throw(ArgumentError("periodic neutral transport requires a common cell velocity"))
    all(d -> iszero(velocity[d]), 1:D) && return nothing
    opening = [_exact_rational(row.inventory) for row in rows]
    return _IonizingESCellTransport{T}(velocity, opening)
end

function _ionizing_es_cell_reservoir(
    g::FourierGrid{D,T},
    rows,
    supply_spec,
    exhaust_spec,
    transport_spec,
) where {D,T}
    transport = _ionizing_es_cell_transport(g, rows, transport_spec)
    supply = _ionizing_es_cell_rates(g, supply_spec, length(rows), "neutral_cell_supply")
    exhaust = _ionizing_es_cell_rates(g, exhaust_spec, length(rows), "neutral_cell_exhaust")
    transport === nothing && supply === nothing && exhaust === nothing && return nothing
    z = zero(_IonizingESQ)
    phase = (
        opening_time = zero(T),
        opening_elapsed = z,
        elapsed = z,
        opening = [_exact_rational(row.inventory) for row in rows],
        last = fill(z, length(rows)),
        total = fill(z, length(rows)),
    )
    return _IonizingESCellReservoir{T}(
        transport,
        supply,
        exhaust,
        supply === nothing ? nothing : copy(supply),
        exhaust === nothing ? nothing : copy(exhaust),
        phase,
    )
end

_ionizing_es_cell_rate_record(::Nothing) = nothing
_ionizing_es_cell_rate_record(rate) = _ionizing_es_maxwell_exhaust_rate(rate)

_ionizing_es_cell_exhaust_record(::Nothing) = nothing
_ionizing_es_cell_exhaust_record(rates) = (
    rates = map(_ionizing_es_cell_rate_record, rates),
    policy = :post_reaction_integrated_frequency_drain_v2,
)

_ionizing_es_cell_supply_record(::Nothing) = nothing
_ionizing_es_cell_supply_record(rates) = (
    rates = map(_ionizing_es_cell_rate_record, rates),
    policy = :integrated_supply_before_post_drift_ionization_v1,
)

_ionizing_es_cell_transport_record(transport) = (
    velocity = transport.velocity,
    policy = :periodic_piecewise_constant_overlap_before_cell_supply_v2,
)

_ionizing_es_cell_rate(::Nothing, j) = nothing
_ionizing_es_cell_rate(rates, j) = rates[j]

_ionizing_es_cell_integral(::Nothing, opening, closing) = zero(_IonizingESQ)
_ionizing_es_cell_integral(rate, opening, closing) =
    _ionizing_es_maxwell_exposure(rate, opening, closing)

function _ionizing_es_cell_available(phase, last_reaction, j)
    available = phase.opening[j]
    iszero(last_reaction[j]) || (available -= last_reaction[j])
    iszero(phase.last[j]) || (available -= phase.last[j])
    return available
end

function _ionizing_es_cell_displacement(g::FourierGrid{D}, velocity, dt) where {D}
    duration = _exact_rational(dt)
    return ntuple(Val(D)) do d
        return duration * _exact_rational(velocity[d]) * g.n[d] / _exact_rational(g.L[d])
    end
end

function _ionizing_es_translate_cells(weights, shape::NTuple{D,Int}, displacement) where {D}
    source = weights
    buffer = nothing
    stride = 1
    for d = 1:D
        count = shape[d]
        block_size = stride * count
        if count > 1
            offset = floor(BigInt, displacement[d])
            shift = Int(mod(offset, count))
            fraction = displacement[d] - offset
            if !iszero(shift) || !iszero(fraction)
                destination = buffer === nothing ? similar(weights) : buffer
                # Each donor loses exactly the rounded weight its neighbor gains.
                moved =
                    iszero(fraction) ? nothing :
                    map(weight -> _ionizing_es_round_down(fraction * weight), source)
                for block = 0:block_size:(length(weights)-block_size), i = 0:(count-1)
                    target = block + i * stride
                    upstream = mod(i - shift, count)
                    near = block + upstream * stride
                    if moved === nothing
                        copyto!(destination, target + 1, source, near + 1, stride)
                    else
                        far = block + mod(upstream - 1, count) * stride
                        for k = 1:stride
                            destination[target+k] = source[near+k] - moved[near+k] + moved[far+k]
                        end
                    end
                end
                # Preserve the accepted pre-translation weights for checkpoint replay.
                source, buffer = destination, source === weights ? nothing : source
            end
        end
        stride = block_size
    end
    return source === weights ? copy(weights) : source
end

function _ionizing_es_supply_cells!(weights, supply, opening, elapsed)
    supply === nothing && return weights
    for j in eachindex(weights, supply)
        rate = supply[j]
        if rate !== nothing
            weights[j] += _ionizing_es_cell_integral(rate, opening, elapsed)
        end
    end
    return weights
end

function _ionizing_es_cell_opening(reservoir, last_reaction, elapsed, g, dt)
    phase = reservoir.phase
    available = map(eachindex(phase.opening)) do j
        return _ionizing_es_cell_available(phase, last_reaction, j)
    end
    all(>=(0), available) || throw(ArgumentError("accepted cold cell stock must be nonnegative"))
    transport = reservoir.transport
    if transport === nothing
        opening = available
        transport_opening = nothing
    else
        displacement = _ionizing_es_cell_displacement(g, transport.velocity, dt)
        opening = _ionizing_es_translate_cells(available, g.n, displacement)
        transport_opening = available
    end
    _ionizing_es_supply_cells!(opening, reservoir.supply, phase.elapsed, elapsed)
    return (; opening, transport_opening)
end

_ionizing_es_cell_weight(::Nothing, j) = zero(_IonizingESQ)
_ionizing_es_cell_weight(amounts, j) = amounts[j]

_ionizing_es_cell_drain(::Nothing, opening, closing, inventory) = zero(_IonizingESQ)
function _ionizing_es_cell_drain(rate, opening, closing, inventory)
    iszero(inventory) && return zero(_IonizingESQ)
    exposure = _ionizing_es_maxwell_exposure(rate, opening, closing)
    iszero(exposure) && return zero(_IonizingESQ)
    return _ionizing_es_round_down(inventory * (exposure / (1 + exposure)))
end

function _ionizing_es_cell_reservoir_candidate(reservoir, time, elapsed, opening, reaction)
    earlier = reservoir.phase
    last, total = if reservoir.exhaust === nothing
        earlier.last, earlier.total
    else
        withdrawn = map(eachindex(opening)) do j
            inventory = opening[j] - _ionizing_es_cell_weight(reaction, j)
            inventory >= 0 ||
                throw(ArgumentError("ionization exceeds cold cell inventory before drain"))
            return _ionizing_es_cell_drain(
                reservoir.exhaust[j],
                earlier.elapsed,
                elapsed,
                inventory,
            )
        end
        withdrawn, map(+, earlier.total, withdrawn)
    end
    return (; opening_time = time, opening_elapsed = earlier.elapsed, elapsed, opening, last, total)
end

# The spacing at the minimum interval 2floatmin(T) is twice the smallest
# subnormal. Every interval and therefore every sum lies on that lattice.
# For longer runs bound the public clock error by the final predecessor
# gap per addition. The individual intervals are not recorded.
function _ionizing_es_cell_elapsed_matches(elapsed, time::T, step) where {T}
    qtime = _exact_rational(time)
    iszero(step) && return iszero(time) && iszero(elapsed)
    time >= _resolved_clock_lower_bound(T, step) || return false
    step == 1 && return elapsed == qtime
    minimum_step = _exact_rational(2floatmin(T))
    elapsed >= step * minimum_step && _step_time_on_grid(elapsed, _step_time_denominator(T) ÷ 2) ||
        return false
    bound = step * (qtime - _exact_rational(prevfloat(time)))
    abs(elapsed - qtime) <= bound || return false
    return step != 2 || _source_two_intervals(elapsed, time, minimum_step)
end

# A periodic remap never crosses a face normal to a zero component of
# the common velocity. Keep each such coordinate fixed when summing
# the inventory and source terms over a line, plane or the whole box.
function _ionizing_es_transport_region(velocity, index::NTuple{D,Int}) where {D}
    return ntuple(d -> iszero(velocity[d]) ? index[d] : 1, Val(D))
end

# Along each moving axis the integer shift is a sum of independent
# rounded displacements. Its variance is the sum of f(1-f) over their
# fractional parts. An integer variable with mean at distance r from
# the nearest integer has variance at least r(1-r). For the upper bound,
# the sum of the fractions in the direction of travel cannot exceed the
# total distance. Apply concavity, stopping at the maximum f = 1/2.
function _ionizing_es_cold_motion(
    g::FourierGrid{D},
    velocity,
    elapsed,
    uncertainty,
    steps,
) where {D}
    offsets = ntuple(Val(D)) do d
        if g.n[d] == 1 || iszero(velocity[d])
            z = zero(_IonizingESQ)
            return (shift = 0, certain = true, variance = (z, z), base = 0, fraction = z, error = z)
        end
        rate = _exact_rational(velocity[d]) * g.n[d] / _exact_rational(g.L[d])
        mean = rate * elapsed
        whole = round(BigInt, mean)
        distance, spread = abs(mean - whole), abs(rate) * uncertainty
        r = max(zero(distance), distance - spread)
        f = min(one(distance) / 2, (abs(mean) + spread) / steps)
        limits = (r * (1 - r), steps * f * (1 - f))
        base = floor(BigInt, mean)
        fraction = mean - base
        error =
            limits[2] - fraction * (1 - fraction) + spread * (1 + abs(2fraction - 1) + spread)
        return (;
            shift = Int(mod(whole, g.n[d])),
            certain = 3 * (distance + spread) <= 2,
            variance = limits,
            base = Int(mod(base, g.n[d])),
            fraction,
            error,
        )
    end
    # If the rounded clock leaves a shift uncertain by more than 2/3,
    # use only the bounds that allow for that uncertainty.
    shift = all(row -> row.certain, offsets) ? map(row -> row.shift, offsets) : nothing
    drift = _ionizing_es_cold_drift(g.n, offsets)
    return (; shift, variance = map(row -> row.variance, offsets), drift)
end

_ionizing_es_cold_shift(g, velocity, elapsed, uncertainty) =
    _ionizing_es_cold_motion(g, velocity, elapsed, uncertainty, 1).shift

# Write the estimated mean shift as m + f with integer m and 0 <= f < 1.
# For an integer shift m + L, linear extrapolation from m and m + 1
# differs from the shifted mass by at most L(L-1) times the initial
# range (zero at L = 0 and 1). If E[L] = f + e, averaging gives
# E[L(L-1)] = Var(L) - f(1-f) + (2f-1)e + e². Add |e| times the
# range for the difference between the actual and estimated means.
# Across axes these errors add because each average is a contraction.
function _ionizing_es_cold_drift(shape::NTuple{D,Int}, offsets) where {D}
    error = sum(row -> row.error, offsets)
    error >= 1 && return nothing
    fractions = map(row -> row.fraction, offsets)
    scale = prod(denominator, fractions)
    corners = map(f -> iszero(f) ? 1 : 2, fractions)
    terms = map(CartesianIndices(corners)) do corner
        shift = ntuple(d -> mod(offsets[d].base + corner[d] - 1, shape[d]), Val(D))
        weight = prod(1:D) do d
            a, b = numerator(fractions[d]), denominator(fractions[d])
            corner[d] == 1 ? b - a : a
        end
        return (; shift, weight)
    end
    return (; error, scale, terms)
end

# The initial masses and all rounded transfers are dyadic. In a coherent
# cold bath the carrier holds the conserved total less the other rounded
# masses, so it too is dyadic. Use a common quantum within each region
# and reusable integers for the jumps and squares. No ledger is mutated.
function _ionizing_es_cold_power(weights)
    power = 0
    for w in weights
        d = denominator(w)
        d > 0 && count_ones(d) == 1 ||
            throw(ArgumentError("unforced cold cell masses must be dyadic"))
        power = max(power, trailing_zeros(d))
    end
    return power
end

function _ionizing_es_cold_integer!(integer, w, power)
    return Base.GMP.MPZ.mul_2exp!(integer, numerator(w), power - trailing_zeros(denominator(w)))
end

# Once the masses share a binary unit, compare and sum the integers
# directly, including masses that came from different clock intervals.
function _ionizing_es_cold_stats(weights::AbstractArray{Q,D}, power) where {Q,D}
    mpz = Base.GMP.MPZ
    lo = _ionizing_es_cold_integer!(BigInt(0), first(weights), power)
    hi, x = deepcopy(lo), BigInt(0)
    # Even periods admit alternating signs. Sum the parity classes in the
    # existing pass, then form all signed sums with at most eight bins.
    shape = map(n -> iseven(n) ? 2 : 1, size(weights))
    bins = [BigInt(0) for _ in CartesianIndices(shape)]
    for cell in CartesianIndices(weights)
        _ionizing_es_cold_integer!(x, weights[cell], power)
        x < lo && mpz.set!(lo, x)
        x > hi && mpz.set!(hi, x)
        slot = ntuple(d -> isodd(cell[d]) ? 1 : shape[d], Val(D))
        mpz.add!(bins[slot...], x)
    end
    for d = 1:D, b in CartesianIndices(bins)
        b[d] == 2 || continue
        a = CartesianIndex(Base.setindex(Tuple(b), 1, d))
        # The conversion scratch is idle now. Keep both outputs in
        # the original bins without allocating two new integers per pair.
        mpz.set!(x, bins[a])
        mpz.add!(bins[a], bins[b])
        mpz.sub!(bins[b], x, bins[b])
    end
    stats = map(n -> _exact_rational(_DyadicSum(n, -power)), (lo, hi, first(bins)))
    return stats..., bins
end

# A cyclic shift preserves or reverses each signed sum. A convex average
# can only reduce its magnitude. A rounded transfer changes two cells, so
# its contribution to the signed sum is at most twice its remainder.
function _ionizing_es_check_cold_modes(initial, saved, power, margin)
    length(initial) == 1 && return nothing
    limit = floor(BigInt, _exact_binary_scale(margin, power + 1))
    for k = 2:length(initial)
        abs(saved[k]) <= abs(initial[k]) + limit ||
            throw(ArgumentError("periodic transport cannot increase alternating cold cell mass"))
    end
    return nothing
end

function _ionizing_es_check_cold_drift(
    start::AbstractArray{Q,D},
    values,
    drift,
    power,
    margin,
    span,
) where {Q,D}
    mpz = Base.GMP.MPZ
    tolerance = margin + drift.error * span
    limit = floor(BigInt, _exact_binary_scale(tolerance * drift.scale, power))
    x, delta = BigInt(0), BigInt(0)
    for cell in CartesianIndices(start)
        _ionizing_es_cold_integer!(delta, values[cell], power)
        mpz.mul!(delta, drift.scale)
        for term in drift.terms
            src = ntuple(d -> mod1(cell[d] - term.shift[d], size(start, d)), Val(D))
            _ionizing_es_cold_integer!(x, start[src...], power)
            mpz.mul!(x, term.weight)
            mpz.sub!(delta, x)
        end
        delta < 0 && mpz.neg!(delta)
        delta <= limit || throw(ArgumentError("cold cell drift disagrees with the transport clock"))
    end
    return nothing
end

function _ionizing_es_cell_jumps(weights, axis, power)
    mpz = Base.GMP.MPZ
    variation, squared = BigInt(0), BigInt(0)
    x, y = BigInt(0), BigInt(0)
    for cell in CartesianIndices(weights)
        next = cell[axis] == size(weights, axis) ? 1 : cell[axis] + 1
        neighbor = Base.setindex(Tuple(cell), next, axis)
        _ionizing_es_cold_integer!(x, weights[cell], power)
        _ionizing_es_cold_integer!(y, weights[neighbor...], power)
        mpz.sub!(y, x, y)
        y < 0 && mpz.neg!(y)
        mpz.add!(variation, y)
        mpz.mul!(y, y)
        mpz.add!(squared, y)
    end
    return _exact_rational(_DyadicSum(variation, -power)),
    _exact_rational(_DyadicSum(squared, -2power))
end

_ionizing_es_cell_variation(weights, axis, power) =
    first(_ionizing_es_cell_jumps(weights, axis, power))

function _ionizing_es_cold_squares(start::AbstractArray{Q,D}, values, shift, power) where {Q,D}
    mpz = Base.GMP.MPZ
    loss, distance = BigInt(0), BigInt(0)
    x, y, delta = BigInt(0), BigInt(0), BigInt(0)
    for cell in CartesianIndices(start)
        destination = ntuple(Val(D)) do d
            return shift === nothing ? cell[d] : mod1(cell[d] + shift[d], size(start, d))
        end
        _ionizing_es_cold_integer!(x, start[cell], power)
        _ionizing_es_cold_integer!(y, values[destination...], power)
        mpz.sub!(delta, x, y)
        mpz.add!(x, y)
        mpz.mul!(x, delta)
        mpz.add!(loss, x)
        if shift !== nothing
            mpz.mul!(delta, delta)
            mpz.add!(distance, delta)
        end
    end
    square(n) = _exact_rational(_DyadicSum(n, -2power))
    return square(loss), square(distance)
end

# An unforced cold gas with one velocity cannot acquire a new extremum
# by translation. In a cold-stock sweep each cell differs from its
# convex combination by the difference of two downward rounding errors.
# Each is at most 2^-127 times the region's weight, and they cancel on
# a uniform region. The moment remap rounds only once per step, but its
# carrier may take the remainders from every cell in the box.
function _ionizing_es_check_cold_mixing(
    shape::NTuple{D,Int},
    velocity,
    steps,
    initial,
    opening;
    moments = false,
    shift = nothing,
    variance = nothing,
    drift = nothing,
    additions = nothing,
    withdrawals = nothing,
) where {D}
    regions = _ionizing_es_transport_region(velocity, shape)
    axes_moved = count(d -> regions[d] != shape[d], 1:D)
    factor = _exact_binary_scale(steps, 1 - _IONIZING_ES_STOCK_BITS)
    global_error = moments ? factor * _ionizing_es_sum_weights(initial) : zero(_IonizingESQ)
    seeds, saved = reshape(initial, shape), reshape(opening, shape)
    for region in CartesianIndices(regions)
        gain = _ionizing_es_cell_weight(additions, region)
        removed = _ionizing_es_cell_weight(withdrawals, region)
        cells = ntuple(Val(D)) do d
            iszero(velocity[d]) ? (region[d]:region[d]) : (1:shape[d])
        end
        start = view(seeds, cells...)
        values = view(saved, cells...)
        # A partial interval of a profiled feed can leave odd denominators.
        # Round for the integer comparisons only. Account for every discarded
        # bit as an additional withdrawal without changing the stored ledger.
        if !iszero(gain) && any(w -> count_ones(denominator(w)) != 1, values)
            rounded = map(_ionizing_es_round_down, values)
            removed += _ionizing_es_sum_weights(values) - _ionizing_es_sum_weights(rounded)
            values = rounded
        end
        power = max(_ionizing_es_cold_power(start), _ionizing_es_cold_power(values))
        lo, hi, initial_mass, initial_modes = _ionizing_es_cold_stats(start, power)
        low, high, saved_mass, saved_modes = _ionizing_es_cold_stats(values, power)
        unforced = iszero(gain) && iszero(removed)
        rounding = if moments || (unforced && lo == hi)
            global_error
        else
            factor * axes_moved * (initial_mass + gain)
        end
        if moments && prod(regions) > 1
            abs(saved_mass + removed - initial_mass) <= global_error ||
                throw(ArgumentError("cold cell transport changed a region's mass"))
        end
        # Each later translation is positive and preserves total mass.
        # Earlier gains and losses therefore contribute at most their
        # separate totals, and a rounded transfer contributes to both.
        lo - removed - rounding <= low && high <= hi + gain + rounding ||
            throw(ArgumentError("periodic transport cannot concentrate or dilute this cold gas"))
        margin = max(gain, removed) + rounding
        variation = gain + removed + 2rounding
        if lo == hi && unforced
            moments && _ionizing_es_check_cold_modes(initial_modes, saved_modes, power, margin)
            continue
        end
        # Each overlap is a convex average of periodic shifts, so it cannot
        # increase the sum of absolute jumps along any axis. Each rounding
        # remainder changes two cell masses and each cell borders two jumps.
        least = most = zero(_IonizingESQ)
        for d = 1:D
            size(start, d) > 1 || continue
            start_tv, start_sq = _ionizing_es_cell_jumps(start, d, power)
            saved_tv, saved_sq = _ionizing_es_cell_jumps(values, d, power)
            saved_tv <= start_tv + 2variation ||
                throw(ArgumentError("periodic transport cannot increase cold cell variation"))
            if variance !== nothing
                # The jump errors have L1 norm at most 4 margin and
                # each pair of rounded and exact jumps sums in absolute
                # value to at most 2(hi + margin).
                low_var, high_var = variance[d]
                least += low_var * max(0, saved_sq - 8 * (hi + margin) * margin)
                most += high_var * start_sq
            end
        end
        # Without rounding, write Y = E[S^K X] for the random integer
        # translation of the seeds X. The loss B = ||X||² - ||Y||² is
        # E||S^K X - Y||². Each fractional sweep f dissipates f(1-f)
        # times its incoming squared gradient. Later sweeps contract
        # gradients, so sum_d Var(K_d) ||grad_d Y||² <= B.
        #
        # For m within 2/3 of E[K_d], integrality gives E[(K_d-m)²]
        # <= 3 Var(K_d). Telescoping along the moving axes and applying
        # Cauchy bounds E||S^(m-K) Y - Y||² by 3 axes_moved B. Therefore
        # ||S^m X - Y||² <= (1 + sqrt(3 axes_moved))² B <= 4(1+axes_moved) B.
        # The positive and negative perturbations each sum to at
        # most margin. They can add at most error to ||Y||², twice that
        # to the distance from the expected shift.
        loss, distance = _ionizing_es_cold_squares(start, values, shift, power)
        error = (2hi + margin) * margin
        loss + error >= 0 && distance <= 4 * (1 + axes_moved) * (loss + error) + 2error ||
            throw(ArgumentError("cold cell mixing disagrees with the transport clock"))
        # Every intermediate gradient lies between the starting and
        # final norms. This also excludes too little or too much mixing
        # when the mean displacement spans only a fraction of a cell.
        if variance !== nothing
            least - error <= loss <= most + error ||
                throw(ArgumentError("cold cell contrast disagrees with the transport clock"))
        end
        drift === nothing ||
            _ionizing_es_check_cold_drift(start, values, drift, power, margin, hi - lo)
        _ionizing_es_check_cold_modes(initial_modes, saved_modes, power, variation / 2)
    end
    return nothing
end

function _ionizing_es_validate_cell_reservoir(
    phase,
    reservoir::_IonizingESCellReservoir{T},
    stock,
    history,
    g,
    transport_opening,
    time,
    step,
    dt,
) where {T}
    phase isa _IonizingESCellReservoirPhase{T} &&
        isfinite(phase.opening_elapsed) &&
        isfinite(phase.elapsed) ||
        throw(ArgumentError("invalid ionizing ES cold cell reservoir phase"))
    # These exact value ledgers are copied separately from serialized
    # configuration. Their BigInt values may share storage internally.
    arrays = (phase.opening, phase.last, phase.total)
    for i in eachindex(arrays), j = 1:(i-1)
        !_particle_arrays_mightalias(arrays[i], arrays[j]) ||
            throw(ArgumentError("cold cell reservoir requires independent inventory arrays"))
    end
    if iszero(step)
        isequal(phase.opening_time, zero(T)) &&
            iszero(phase.opening_elapsed) &&
            iszero(phase.elapsed) ||
            throw(ArgumentError("initial cold cell reservoir clock must be zero"))
    else
        _validated_step_clock(phase.opening_time, step - 1, dt) == (time, step) &&
            phase.elapsed - phase.opening_elapsed == _exact_rational(dt) &&
            (
                step != 1 ||
                (isequal(phase.opening_time, zero(T)) && iszero(phase.opening_elapsed))
            ) &&
            _ionizing_es_cell_elapsed_matches(
                phase.opening_elapsed,
                phase.opening_time,
                step - 1,
            ) &&
            _ionizing_es_cell_elapsed_matches(phase.elapsed, time, step) || throw(
            ArgumentError("cold cell reservoir clock differs from the last accepted interval"),
        )
    end
    length(phase.opening) == length(phase.last) == length(phase.total) == length(stock) ||
        throw(ArgumentError("cold cell reservoir witness differs from the configured grid"))
    all(array -> all(isfinite, array), arrays) ||
        throw(ArgumentError("cold cell reservoir inventories must be finite"))
    transport = reservoir.transport
    transported, transport_supply_bound = if transport === nothing
        nothing, nothing
    else
        transport_opening isa Vector{_IonizingESQ} &&
            length(transport_opening) == length(stock) &&
            all(w -> isfinite(w) && w >= 0, transport_opening) &&
            all(array -> !_particle_arrays_mightalias(array, transport_opening), arrays) ||
            throw(ArgumentError("invalid pre-translation cold cell transport witness"))
        regions = _ionizing_es_transport_region(transport.velocity, g.n)
        supplied = fill(zero(_IonizingESQ), regions)
        accounted = copy(supplied)
        additions = copy(supplied)
        withdrawals = copy(supplied)
        for (j, cell) in enumerate(CartesianIndices(g.n))
            region = CartesianIndex(_ionizing_es_transport_region(transport.velocity, Tuple(cell)))
            rate = _ionizing_es_cell_rate(reservoir.supply, j)
            added = _ionizing_es_cell_integral(rate, zero(_IonizingESQ), phase.opening_elapsed)
            supplied[region] += _exact_rational(stock[j].inventory) + added
            old_reaction = history.used[j] - history.last_used[j]
            old_exhaust = phase.total[j] - phase.last[j]
            taken = old_reaction + old_exhaust
            accounted[region] += transport_opening[j] + taken
            iszero(added) || (additions[region] += added)
            iszero(taken) || (withdrawals[region] += taken)
        end
        accounted == supplied ||
            throw(ArgumentError("pre-translation stock disagrees with its net source budget"))
        if step <= 1
            all(
                j -> transport_opening[j] == _exact_rational(stock[j].inventory),
                eachindex(transport_opening),
            ) || throw(ArgumentError("initial pre-translation stock differs from its seeds"))
        elseif step > 2
            initial = [_exact_rational(row.inventory) for row in stock.rows]
            motion = _ionizing_es_cold_motion(
                g,
                transport.velocity,
                phase.opening_elapsed,
                0,
                step - 1,
            )
            _ionizing_es_check_cold_mixing(
                g.n,
                transport.velocity,
                step - 1,
                initial,
                transport_opening;
                additions,
                withdrawals,
                motion...,
            )
        end
        displacement = _ionizing_es_cell_displacement(g, transport.velocity, dt)
        _ionizing_es_translate_cells(transport_opening, g.n, displacement), supplied
    end
    # At the second step the entire first interval is still known. Replay
    # its translation from the initial cells before checking supply, all
    # earlier birth debits, and the first drain.
    first_translation = if step == 2 && transport !== nothing
        seeds = [_exact_rational(row.inventory) for row in stock.rows]
        shift = _ionizing_es_cell_displacement(g, transport.velocity, phase.opening_time)
        _ionizing_es_translate_cells(seeds, g.n, shift)
    else
        nothing
    end
    for j in eachindex(phase.opening)
        previous = phase.total[j] - phase.last[j]
        opening_reaction = history.used[j] - history.last_used[j]
        initial = _exact_rational(stock[j].inventory)
        supply_rate = _ionizing_es_cell_rate(reservoir.supply, j)
        exhaust_rate = _ionizing_es_cell_rate(reservoir.exhaust, j)
        latest_supply =
            _ionizing_es_cell_integral(supply_rate, phase.opening_elapsed, phase.elapsed)
        before_supply, supply_bound = if transported === nothing
            prior_supply = _ionizing_es_cell_integral(
                supply_rate,
                zero(_IonizingESQ),
                phase.opening_elapsed,
            )
            bound = initial + prior_supply
            bound - opening_reaction - previous, bound
        else
            cell = CartesianIndices(g.n)[j]
            region = _ionizing_es_transport_region(transport.velocity, Tuple(cell))
            transported[j], transport_supply_bound[region...]
        end
        if step == 2
            start = zero(phase.opening_elapsed)
            supplied = if first_translation === nothing
                supply_bound
            else
                first_translation[j] +
                _ionizing_es_cell_integral(supply_rate, start, phase.opening_elapsed)
            end
            prior = supplied - opening_reaction
            prior >= 0 &&
                previous ==
                _ionizing_es_cell_drain(exhaust_rate, start, phase.opening_elapsed, prior) &&
                (first_translation === nothing || transport_opening[j] == prior - previous) ||
                throw(ArgumentError("first cold cell reservoir interval differs from replay"))
        elseif step > 2 &&
               (!iszero(previous) || (transported === nothing && exhaust_rate !== nothing))
            exposure = _ionizing_es_cell_integral(
                exhaust_rate,
                zero(phase.opening_elapsed),
                phase.opening_elapsed,
            )
            _ionizing_es_exhaust_bound(previous, supply_bound, exposure) ||
                throw(ArgumentError("earlier cold cell drain exceeds the integrated exposure"))
            if transported === nothing && exposure > 0
                # Without transport the mass before every earlier drain is at
                # least the initial stock minus earlier reactions and drains.
                # Apply the same rounded lower bound as for a homogeneous bath.
                scale = big(1) << (_IONIZING_ES_STOCK_BITS - 1)
                scale * (1 + exposure) * previous >=
                (scale - 1) * exposure * (initial - opening_reaction) ||
                    throw(ArgumentError("earlier cold cell drain is below its exposure bound"))
            end
        end
        after_reaction = phase.opening[j] - history.last_used[j]
        before_supply >= 0 &&
            phase.opening[j] == before_supply + latest_supply &&
            0 <= phase.last[j] <= after_reaction &&
            previous >= 0 &&
            (step > 1 || (iszero(previous) && iszero(opening_reaction))) &&
            phase.last[j] == _ionizing_es_cell_drain(
                exhaust_rate,
                phase.opening_elapsed,
                phase.elapsed,
                after_reaction,
            ) || throw(
            ArgumentError(
                "cold cell reservoir witness differs from its reaction and stock balance",
            ),
        )
    end
    return phase.opening
end

function _ionizing_es_cell_exhaust_diagnostics(st, phase)
    receipt(weights) =
        (removed_weight = copy(weights), removed = _ionizing_es_stream_bulk(st, weights))
    return (
        opening_elapsed = phase.opening_elapsed,
        elapsed = phase.elapsed,
        last = receipt(phase.last),
        total = receipt(phase.total),
    )
end

function _ionizing_es_cell_supply_diagnostics(st, reservoir)
    phase = reservoir.phase
    function receipt(opening)
        weights = map(reservoir.supply) do rate
            return _ionizing_es_cell_integral(rate, opening, phase.elapsed)
        end
        return (added_weight = weights, added = _ionizing_es_stream_bulk(st, weights))
    end
    return (
        opening_elapsed = phase.opening_elapsed,
        elapsed = phase.elapsed,
        last = receipt(phase.opening_elapsed),
        total = receipt(zero(_IonizingESQ)),
    )
end

function _ionizing_es_cell_transport_diagnostics(st, reservoir)
    transport = reservoir.transport
    phase = reservoir.phase
    after = map(eachindex(phase.opening)) do j
        rate = _ionizing_es_cell_rate(reservoir.supply, j)
        supplied = _ionizing_es_cell_integral(rate, phase.opening_elapsed, phase.elapsed)
        return phase.opening[j] - supplied
    end
    displacement =
        _ionizing_es_cell_displacement(st.inner.g, transport.velocity, st.inner.last_dt[])
    return (
        velocity = transport.velocity,
        cell_displacement = displacement,
        before_weight = copy(transport.opening),
        after_weight = after,
        before = _ionizing_es_stream_bulk(st, transport.opening),
        after = _ionizing_es_stream_bulk(st, after),
    )
end
