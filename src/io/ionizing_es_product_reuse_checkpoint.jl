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

# The donor alone usually proves that the Bernoulli probability was
# positive. Near underflow, sum the available hazards before rounding.
# More than one donor can contribute even when each depth rounds to zero.
function _ionizing_es_product_probability(
    g::FourierGrid{D,T},
    geometry,
    record,
    available,
    frames,
    row,
    step,
    elapsed,
    h,
    scale,
    law,
    threshold,
) where {D,T}
    v = map(_exact_rational, row.before)
    total = zero(_IonizingESQ)
    for j in eachindex(available)
        record.events[j].step < step || break
        iszero(available[j]) && continue
        if geometry !== nothing
            cell = _ionizing_es_product_cell(g, row.position, geometry.strides)
            donor = _ionizing_es_product_source_cell(
                g,
                record.transport.origins[j],
                elapsed,
                frames[j],
                geometry.masses,
                geometry.periods,
                geometry.strides,
            )
            donor == cell || continue
        end
        squared = sum(abs2, map(-, v, frames[j]))
        squared > threshold || continue
        coefficient = _ionization_target_coefficient(law, scale * available[j], squared)
        coefficient === nothing && continue
        total += coefficient * _scaled_positive_rational_root(T, squared, RoundNearest)
    end
    return _ionization_hazard_probability(T, h, total)
end

# Older products left over at the end of this interval were available
# throughout the batch. They give a lower bound on every primary's hazard.
# Newborn electrons have no turn. Each forced reaction needs a separate
# birth at the primary's position and weight, in primary order.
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
    remaining = record.total.neutral - record.last.neutral - phase.total.neutral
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

    g = st.inner.g
    elapsed = record.transport.elapsed
    batch = if residence_geometry !== nothing
        _ionizing_es_residence_batch(
            st,
            available,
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
    end
    previous = n
    for p = 1:n
        position = map(x -> x[p], e.x)
        before = map(v -> v[p], e.v)
        if batch === nothing
            probability = _ionizing_es_product_probability(
                g,
                geometry,
                record,
                available,
                frames,
                (; position, before),
                phase.step,
                elapsed,
                h,
                scale,
                law,
                threshold,
            )
            probability < 1 && continue
        else
            cell = _ionizing_es_residence_cell(g, residence_geometry, position)
            _ionizing_es_residence_event(batch, before, cell, () -> latest) === nothing && continue
        end
        previous = _ionizing_es_forced_birth(e, p, previous, "neutral product") do k
            use = record.product_uses[length(record.product_uses)-births+k-n]
            isequal(before, use.after)
        end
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
            if !_surely_draws(T, _enclose(coefficient) * speed * _enclose(h))
                probability = _ionizing_es_product_probability(
                    g,
                    geometry,
                    record,
                    available,
                    frames,
                    row,
                    birth.step,
                    elapsed,
                    h,
                    scale,
                    law,
                    threshold,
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
    _ionizing_es_product_survivors(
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
    return (;
        available,
        velocities,
        last_stock,
        total_stock,
        earlier_births,
        last_bath_work = something(last_work.bath_work),
        bath_work = something(work.bath_work),
    )
end
