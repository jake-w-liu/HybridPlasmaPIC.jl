const _IonizingESProductMoments =
    @NamedTuple{mass::_IonizingESQ, energy::_IonizingESQ, momentum::NTuple{3,_IonizingESQ}}
const _IonizingESProductReplay{T} = @NamedTuple{
    available::Vector{_IonizingESQ},
    velocities::Vector{NTuple{3,T}},
    last_stock::_IonizingESProductMoments,
    total_stock::_IonizingESProductMoments,
    earlier_births::_IonizingESProductMoments,
    last_bath_work::_IonizingESQ,
    bath_work::_IonizingESQ,
}

# Both chronological product creation and product consumption use this cursor
# over the already validated coalesced duration runs.
_ionizing_es_product_time_cursor() = (index = 0, start = 0, stop = 0, elapsed = zero(_IonizingESQ))

function _ionizing_es_replay_product_time(intervals, cursor, step)
    run_index, run_start, run_stop, run_elapsed = cursor
    Q = _exact_rational
    while step > run_stop
        if run_index != 0
            run = intervals[run_index]
            run_elapsed += run.count * Q(run.dt)
        end
        run_index += 1
        run_start = run_stop
        run_stop += intervals[run_index].count
    end
    elapsed = run_elapsed + (step - run_start) * Q(intervals[run_index].dt)
    return (index = run_index, start = run_start, stop = run_stop, elapsed = run_elapsed), elapsed
end

function _ionizing_es_replay_residence_sample(
    g,
    geometry,
    batch,
    row::_IonizingESResidenceProductUse{D,T},
    weight,
) where {D,T}
    sample = row.sample
    denominator(sample.time) > 0 && sample.time >= 0 ||
        throw(ArgumentError("ballistic residence checkpoint event time is invalid"))
    # A scalar Xoshiro draw is an unsigned integer times 2^-precision(T).
    possible(x) = !signbit(x) && x < 1 && isinteger(ldexp(x, precision(T)))
    possible(sample.clock_draw) && (sample.donor_draw === nothing || possible(sample.donor_draw)) ||
        throw(ArgumentError("ballistic residence checkpoint contains an impossible Xoshiro draw"))
    first_draw = true
    function draw()
        if first_draw
            first_draw = false
            return sample.clock_draw
        end
        sample.donor_draw isa T ||
            throw(ArgumentError("ballistic residence checkpoint lacks its competing donor draw"))
        return sample.donor_draw
    end
    cell = _ionizing_es_residence_cell(g, geometry, row.position)
    hit = _ionizing_es_residence_event(batch, row.before, cell, draw)
    hit !== nothing && batch.products[hit.target] == row.product && isequal(hit.sample, sample) ||
        throw(ArgumentError("ballistic residence checkpoint hazard, time or donor differs"))
    # The next electron of the same step finds the rest of the atom.
    _ionization_withdraw!(batch, hit.target, weight)
    return nothing
end

# Within one birth step older donors stay in their endpoint cell. Debits
# can empty indexed rows but cannot make a new donor available.
function _ionizing_es_replay_product_cells(g, record, available, frames, geometry, elapsed, step)
    cells = Dict{Int,Vector{Int}}()
    for j in eachindex(available)
        record.events[j].step < step || break
        iszero(available[j]) && continue
        cell = _ionizing_es_product_source_cell(
            g,
            record.transport.origins[j],
            elapsed,
            frames[j],
            geometry.masses,
            geometry.periods,
            geometry.strides,
        )
        push!(get!(Vector{Int}, cells, cell), j)
    end
    return cells
end

# The donor alone usually proves that the Bernoulli probability was
# positive. Near underflow, sum the available hazards before rounding.
# More than one donor can contribute even when each depth rounds to zero.
function _ionizing_es_product_probability(
    g::FourierGrid{D,T},
    record,
    available,
    frames,
    row,
    step,
    h,
    scale,
    law,
    threshold,
    targets = nothing;
    chosen = 0,
) where {D,T}
    v = map(_exact_rational, row.before)
    total = zero(_IonizingESQ)
    lower = upper = total
    rows = targets === nothing ? eachindex(available) : targets
    for j in rows
        record.events[j].step < step || break
        iszero(available[j]) && continue
        squared = sum(abs2, map(-, v, frames[j]))
        squared > threshold || continue
        coefficient = _ionization_target_coefficient(law, scale * available[j], squared)
        coefficient === nothing && continue
        j == chosen && (lower = total)
        total += coefficient * _scaled_positive_rational_root(T, squared, RoundNearest)
        j == chosen && (upper = total)
    end
    if chosen > 0 && !iszero(total)
        _ionizing_es_possible_quantile(lower, upper, total, precision(T)) ||
            throw(ArgumentError("neutral product checkpoint donor has no possible draw"))
    end
    return _ionization_hazard_probability(T, h, total)
end

# At a given prefix of ordered births, product debits determine the
# exact stock for the next primary. A skip is possible only if its
# unchanged velocity admits a miss. As the prefix grows, exposure
# cannot increase. Products formed in this step have no turn yet.
function _ionizing_es_product_survivors(
    st::IonizingElectrostaticPIC{D,T},
    phase,
    record,
    available,
    frames,
    geometry,
    residence_geometry,
    scale,
    law,
    threshold,
) where {D,T}
    remaining =
        record.total.neutral - record.last.neutral - phase.total.neutral + phase.last.neutral
    iszero(remaining) && return nothing
    e = phase.inner.species[1]
    births = phase.last.events
    n = length(e.id) - births
    n > births || return nothing
    older = length(record.events) - record.last.events
    # The donor velocity is a convex combination of its parents. With
    # components bounded by u, the relative speed is at most sqrt(12)u,
    # less than 4u even after rounding the normalized square root.
    u = maximum(v -> maximum(abs, view(v, 1:n)), e.v)
    for j = 1:older
        iszero(available[j]) && continue
        event = record.events[j]
        u = max(u, maximum(abs, event.electron_velocity), maximum(abs, event.ion_velocity))
    end
    # Include atoms spent on this step. Faster donors retired on earlier
    # steps cannot contribute to any of the current hazards.
    first = length(record.product_uses) - births
    for k = (first+1):length(record.product_uses)
        event = record.events[record.product_uses[k].product]
        u = max(u, maximum(abs, event.electron_velocity), maximum(abs, event.ion_velocity))
    end
    Q = _exact_rational
    area = law === nothing ? 1 : maximum(law.cross_section)
    upper = 4Q(u) * scale * area * remaining
    h = phase.inner.last_dt
    latest = prevfloat(one(T))
    if residence_geometry === nothing
        _ionization_hazard_probability(T, h, upper) < 1 && return nothing
    else
        Q(h) * upper <= Q(-log1p(-latest)) && return nothing
    end

    # Restore spent donors privately. Keep only the current prefix and
    # roll its debits back or forward when multiple assignments fit.
    g = st.inner.g
    elapsed = record.transport.elapsed
    opening = copy(available)
    for k = (first+1):length(record.product_uses)
        opening[record.product_uses[k].product] += Q(record.births[k].weight)
    end
    cells = if geometry !== nothing && residence_geometry === nothing
        _ionizing_es_replay_product_cells(g, record, opening, frames, geometry, elapsed, phase.step)
    else
        Dict{Int,Vector{Int}}()
    end
    indices = Int[]
    batch = if residence_geometry !== nothing
        residence = _ionizing_es_residence_batch(
            st,
            opening,
            record.events,
            record.transport.origins,
            older,
            elapsed - Q(h),
            h,
            Int[],
            T[],
            residence_geometry,
            st.product_stock.residence_budget,
        )
        resize!(indices, older)
        for (t, j) in enumerate(residence.products)
            indices[j] = t
        end
        residence
    end
    cursor = Ref(0)
    function forced(p, k)
        while cursor[] != k
            forward = cursor[] < k
            i = first + cursor[] + forward
            j = record.product_uses[i].product
            debit = Q(record.births[i].weight)
            opening[j] += forward ? -debit : debit
            if batch !== nothing
                # Exact residence replay reads the rates, never the sampler's bounds.
                batch.rates[indices[j]] = scale * opening[j]
            end
            cursor[] += forward ? 1 : -1
        end
        position = map(x -> x[p], e.x)
        before = map(v -> v[p], e.v)
        if batch !== nothing
            cell = _ionizing_es_residence_cell(g, residence_geometry, position)
            return _ionizing_es_residence_event(batch, before, cell, () -> latest) !== nothing
        end
        targets = if geometry !== nothing
            cell = _ionizing_es_product_cell(g, position, geometry.strides)
            haskey(cells, cell) || return false
            cells[cell]
        end
        return _ionizing_es_product_probability(
            g,
            record,
            opening,
            frames,
            (; position, before),
            phase.step,
            h,
            scale,
            law,
            threshold,
            targets,
        ) == 1
    end
    return forced
end

# Maximum number of interior face crossings along one axis and the
# first step offset that attains it among n equal steps. Count a face
# at the exact end of a step in neither interval. A fractional
# displacement adds a crossing only when the fractional position
# wraps strictly past one. After a wrap to exactly zero, every
# further wrap is exact if the fraction divides one.
function _ionizing_es_axis_crossings(x, v, width, duration, n)
    iszero(v) && return (big(0), 0)
    shift = abs(v) * duration / width
    offset = mod(sign(v) * x / width, 1)
    base = floor(BigInt, shift)
    part = shift - base
    iszero(part) && return (base - iszero(offset), 0)
    first = ceil(BigInt, (1 - offset) / part)
    first > n && return (base, 0)
    offset + first * part > 1 && return (base + 1, Int(first) - 1)
    if (n - first) * part > 1 && !isinteger(inv(part))
        return (base + 1, Int(first + ceil(BigInt, inv(part))) - 1)
    end
    return (base, 0)
end

include("ionizing_es_residence_budget.jl")

# An active source visits every available donor even if no primary
# ionizes. The hazard shortcut in the survivor check cannot prove that
# a batch respected its budget. Split on donor, withdrawal and duration
# changes so each check sees a fixed set of available donors.
function _ionizing_es_residence_budget(st, phase, record, frames, geometry, residence)
    events, births, transport = record.events, record.births, record.transport
    isempty(events) && return nothing
    _ionizing_es_has_cross_section(st.cross_section) || return nothing
    # Once all electrons recombine there can be no further primary.
    until = isempty(phase.inner.species[1].id) ? last(events).step - 1 : phase.step
    done = first(events).step
    done >= until && return nothing
    g = st.inner.g
    budget = st.product_stock.residence_budget
    Q = _exact_rational
    longest = Q(maximum(run -> run.dt, transport.intervals))
    upper = BigInt(length(events))
    for frame in frames, d in eachindex(g.n)
        g.n[d] == 1 && continue
        upper += ceil(BigInt, abs(frame[d]) * longest / residence.widths[d])
        upper > budget && break
    end
    upper <= budget && return nothing

    available = map(event -> Q(event.debit), events)
    older, k = 0, 1
    cursor = _ionizing_es_product_time_cursor()
    while done < until
        while older < length(events) && events[older+1].step <= done
            older += 1
        end
        while k <= length(births) && births[k].step <= done
            available[record.product_uses[k].product] -= Q(births[k].weight)
            k += 1
        end
        cursor, elapsed = _ionizing_es_replay_product_time(transport.intervals, cursor, done + 1)
        stop = min(cursor.stop, until)
        older < length(events) && (stop = min(stop, events[older+1].step))
        k <= length(births) && (stop = min(stop, births[k].step))
        # Every step with a withdrawal has already replayed its full batch.
        count = stop - done - (k <= length(births) && births[k].step == stop)
        done = stop
        iszero(count) && continue
        h = transport.intervals[cursor.index].dt
        duration = Q(h)
        opening = elapsed - duration
        base = big(0)
        windows = _IonizingESResidenceWindow[]
        for j = 1:older
            iszero(available[j]) && continue
            position = _ionizing_es_product_position(
                g,
                transport.origins[j],
                opening,
                frames[j],
                geometry.masses,
                geometry.periods,
                geometry.strides,
            )
            base += 1
            if older == 1 && length(g.n) == 1
                # A single line needs only the peak of its own axis.
                g.n[1] == 1 && continue
                peak, _ = _ionizing_es_axis_crossings(
                    position[1],
                    frames[j][1],
                    residence.widths[1],
                    duration,
                    count,
                )
                base += peak
            else
                base += _ionizing_es_residence_crossings!(
                    windows,
                    g.n,
                    position,
                    frames[j],
                    residence.widths,
                    duration,
                    count,
                )
            end
        end
        _ionizing_es_residence_excess(windows, count, budget - base) &&
            throw(ArgumentError("ballistic residence segment budget exhausted"))
    end
    return nothing
end

function _ionizing_es_replay_products(st::IonizingElectrostaticPIC{D,T}, phase, record) where {D,T}
    stock = st.product_stock
    uses, events, births = record.product_uses, record.events, record.births
    uses isa typeof(stock.uses) && length(uses) == length(births) ||
        throw(ArgumentError("neutral product checkpoint source rows differ from charged births"))
    Q = _exact_rational
    z = zero(_IonizingESQ)
    available = map(event -> Q(event.debit), events)
    frames = map(event -> _ionizing_es_product_velocity(st, event), events)
    local_stock = _ionizing_es_cell_local(stock)
    residence = _ionizing_es_residence(stock)
    scale, law = _ionizing_es_product_rate_law(st, local_stock)
    g = st.inner.g
    geometry = if local_stock
        (
            masses = map(pair -> Q(last(pair)), st.factors),
            periods = map(Q, g.L),
            strides = _particle_cell_strides(g),
        )
    else
        nothing
    end
    cursor = _ionizing_es_product_time_cursor()
    sampled_step = 0
    elapsed = z
    residence_geometry = residence ? _ionizing_es_residence_geometry(g) : nothing
    residence_batch = nothing
    indexed = nothing
    last_donor = 0
    me = st.factors[1][2]
    threshold = 2Q(st.E_iz) / Q(me)
    work = _IonizingESCooling(z, (z, z, z), z)
    last_work = _IonizingESCooling(z, (z, z, z), z)
    masses = (last = z, total = z)
    energies = (last = z, total = z)
    momenta = (last = (z, z, z), total = (z, z, z))
    first_last = length(births) - phase.last.events + 1
    velocities = Vector{NTuple{3,T}}(undef, phase.last.events)
    # An atom can move between two stored velocities. The newborns take
    # the rounded velocity even in components with no electric response.
    earlier_square = _ExactTripleSum()
    earlier_linear = ntuple(_ -> _ExactProductSum(), 3)
    # An interval at least one draw wide always contains a possible
    # quantile. Bound the entire hazard using all atoms ever produced
    # and four times the largest incoming or parent velocity component.
    parent_speed = zero(T)
    stride = _NO_HAZARD
    if residence_geometry === nothing && !isempty(uses)
        for event in events
            parent_speed = max(
                parent_speed,
                maximum(abs, event.electron_velocity),
                maximum(abs, event.ion_velocity),
            )
        end
        area = law === nothing ? 1 : maximum(law.cross_section)
        spacing = Q(one(T) - prevfloat(one(T)))
        stride = _enclose(4 * scale * area * record.total.neutral * spacing)
    end
    for k in eachindex(uses, births)
        j = uses[k].product
        birth = births[k]
        1 <= j <= length(events) && events[j].step < birth.step || throw(
            ArgumentError("neutral product checkpoint used a product before it was available"),
        )
        weight = Q(birth.weight)
        weight <= available[j] ||
            throw(ArgumentError("neutral product checkpoint exceeds a product's remaining weight"))
        frame, row = frames[j], uses[k]
        all(isfinite, row.before) && all(isfinite, row.after) ||
            throw(ArgumentError("neutral product checkpoint primary velocity is nonfinite"))
        if birth.step != sampled_step
            cursor, elapsed =
                _ionizing_es_replay_product_time(record.transport.intervals, cursor, birth.step)
            sampled_step = birth.step
            indexed = nothing
            if residence_geometry !== nothing
                while last_donor < length(events) && events[last_donor+1].step < birth.step
                    last_donor += 1
                end
                h = record.transport.intervals[cursor.index].dt
                residence_batch = _ionizing_es_residence_batch(
                    st,
                    available,
                    events,
                    record.transport.origins,
                    last_donor,
                    elapsed - Q(h),
                    h,
                    Int[],
                    T[],
                    residence_geometry,
                    stock.residence_budget,
                )
            end
        end
        cell = nothing
        if geometry !== nothing
            if residence_geometry === nothing
                cell = _ionizing_es_product_cell(g, row.position, geometry.strides)
                donor_cell = _ionizing_es_product_source_cell(
                    g,
                    record.transport.origins[j],
                    elapsed,
                    frame,
                    geometry.masses,
                    geometry.periods,
                    geometry.strides,
                )
                cell == donor_cell || throw(
                    ArgumentError("neutral product checkpoint donor differs from the source cell"),
                )
            else
                residence_batch isa _IonizationProductBatch ||
                    throw(ArgumentError("ballistic residence checkpoint lacks the opening stock"))
                _ionizing_es_replay_residence_sample(
                    g,
                    residence_geometry,
                    residence_batch,
                    row::_IonizingESResidenceProductUse{D,T},
                    weight,
                )
            end
            if k >= first_last
                primary = phase.inner.species[1]
                p = length(primary.weight) - (length(births) - k)
                isequal(row.position, map(x -> x[p], primary.x)) || throw(
                    ArgumentError(
                        "neutral product checkpoint source position differs from the birth",
                    ),
                )
            end
        end
        speed_squared = sum(abs2, map(-, map(Q, row.before), frame))
        coefficient = _ionization_target_coefficient(law, scale * available[j], speed_squared)
        speed_squared > threshold &&
            coefficient !== nothing &&
            scale > 0 &&
            isequal(row.after, _ionization_primary_after(frame, row.before, me, st.E_iz, zero(T))) ||
            throw(ArgumentError("neutral product checkpoint target or primary cooling differs"))
        if residence_geometry === nothing
            h = record.transport.intervals[cursor.index].dt
            speed = _enclosed_root(_enclose(speed_squared)) * _ionization_rounding(T)
            hazard = _enclose(coefficient) * speed
            width = stride * _enclose(max(parent_speed, maximum(abs, row.before)))
            if !_surely_draws(T, hazard * _enclose(h)) || !(hazard.lower >= width.upper)
                targets = if cell !== nothing
                    if indexed === nothing
                        indexed = _ionizing_es_replay_product_cells(
                            g,
                            record,
                            available,
                            frames,
                            geometry,
                            elapsed,
                            birth.step,
                        )
                    end
                    indexed[cell]
                end
                probability = _ionizing_es_product_probability(
                    g,
                    record,
                    available,
                    frames,
                    row,
                    birth.step,
                    h,
                    scale,
                    law,
                    threshold,
                    targets;
                    chosen = j,
                )
                probability > 0 || throw(
                    ArgumentError(
                        "neutral product checkpoint birth requires a positive probability",
                    ),
                )
            end
        end
        available[j] -= weight
        _record_ionization_cooling!(work, row.before, row.after, me, birth.weight, frame)
        bulk = _ionizing_es_bulk(st, weight, frame)
        mass_last, energy_last, momentum_last = masses.last, energies.last, momenta.last
        if k >= first_last
            birth.step == phase.step ||
                throw(ArgumentError("neutral product checkpoint latest source step differs"))
            _record_ionization_cooling!(last_work, row.before, row.after, me, birth.weight, frame)
            velocities[k-first_last+1] = map(v -> _from_exact(T, v), frame)
            mass_last += bulk.mass
            energy_last += bulk.energy
            momentum_last = map(+, momentum_last, bulk.momentum)
        else
            for c = 1:3
                u = _from_exact(T, frame[c])
                _add_product!(earlier_linear[c], birth.weight, u)
                _add_product!(earlier_square, birth.weight, u, u)
            end
        end
        masses = (last = mass_last, total = masses.total + bulk.mass)
        energies = (last = energy_last, total = energies.total + bulk.energy)
        momenta = (last = momentum_last, total = map(+, momenta.total, bulk.momentum))
    end
    work.kinetic_loss == phase.total.kinetic_loss &&
        work.recoil == phase.total.recoil &&
        last_work.kinetic_loss == phase.last.kinetic_loss &&
        last_work.recoil == phase.last.recoil &&
        sum(available; init = z) + phase.total.neutral == record.total.neutral ||
        throw(ArgumentError("neutral product checkpoint work or remaining stock differs"))
    if residence_geometry !== nothing
        _ionizing_es_residence_budget(st, phase, record, frames, geometry, residence_geometry)
    end
    required = _ionizing_es_product_survivors(
        st,
        phase,
        record,
        available,
        frames,
        geometry,
        residence_geometry,
        scale,
        law,
        threshold,
    )
    last_stock = (mass = masses.last, energy = energies.last, momentum = momenta.last)
    total_stock = (mass = masses.total, energy = energies.total, momentum = momenta.total)
    unit_mass = Q(me) + Q(st.factors[2][2])
    earlier_births = (
        mass = masses.total - masses.last,
        energy = unit_mass * Q(earlier_square) / 2,
        momentum = map(a -> unit_mass * Q(a), earlier_linear),
    )
    feedback = (;
        available,
        velocities,
        last_stock,
        total_stock,
        earlier_births,
        last_bath_work = something(last_work.bath_work),
        bath_work = something(work.bath_work),
    )
    return feedback, required
end
