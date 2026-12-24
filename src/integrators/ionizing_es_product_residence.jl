function _ionizing_es_residence_geometry(g)
    periods = map(_exact_rational, g.L)
    widths = map(/, periods, g.n)
    cell_bounds = map(width -> _enclose(inv(width)), widths)
    return (; periods, widths, cell_bounds, strides = _particle_cell_strides(g))
end

function _ionizing_es_residence_cell(g::FourierGrid{D}, geometry, position) where {D}
    index = 1
    for d = 1:D
        x = position[d]
        isfinite(x) && 0 <= x < g.L[d] ||
            throw(ArgumentError("ballistic residence primary is outside the periodic box"))
        cell = _certain_cell(x, geometry.cell_bounds[d], g.n[d])
        cell < 0 && (cell = floor(Int, _exact_rational(x) / geometry.widths[d]))
        index += cell * geometry.strides[d]
    end
    return index
end

function _ionizing_es_residence_changes!(
    out,
    stays,
    g::FourierGrid{D},
    geometry,
    position,
    velocity,
    duration,
    target,
    used,
    budget,
) where {D}
    z = zero(_IonizingESQ)
    cells = Vector{Int}(undef, D)
    direction = Vector{Int}(undef, D)
    crossing = Vector{Union{Nothing,_IonizingESQ}}(undef, D)
    spacing = Vector{_IonizingESQ}(undef, D)
    for d = 1:D
        x, v, width = position[d], velocity[d], geometry.widths[d]
        index = x / width
        cell = floor(Int, index)
        # A donor on a face owns the side into which it moves for the
        # following positive interval. A stationary donor owns the upper side.
        v < 0 && isinteger(index) && (cell -= 1)
        cells[d] = mod(cell, g.n[d])
        direction[d] = iszero(v) ? 0 : (v > 0 ? 1 : -1)
        if iszero(v) || g.n[d] == 1
            crossing[d], spacing[d] = nothing, z
        else
            face = (v > 0 ? cell + 1 : cell) * width
            crossing[d], spacing[d] = (face - x) / v, width / abs(v)
        end
    end

    a = z
    while a < duration
        b = duration
        for face in crossing
            face === nothing || (b = min(b, face))
        end
        b > a || throw(ArgumentError("ballistic residence produced a nonpositive cell interval"))
        used[] < budget || throw(ArgumentError("ballistic residence segment budget exhausted"))
        used[] += 1
        cell = 1 + sum(d -> cells[d] * geometry.strides[d], 1:D)
        changes = get!(() -> _IonizationResidenceChange[], out, cell)
        push!(changes, (time = a, target = target, entering = true))
        push!(changes, (time = b, target = target, entering = false))
        push!(get!(() -> _IonizationStay[], stays, cell), (; target, duration = _enclose(b - a)))
        b == duration && break
        for d = 1:D
            if crossing[d] == b
                cells[d] = mod(cells[d] + direction[d], g.n[d])
                crossing[d] = b + spacing[d]
            end
        end
        a = b
    end
    return nothing
end

function _ionizing_es_residence_batch(
    st::IonizingElectrostaticPIC{D,T},
    available,
    events,
    origins,
    last_donor,
    opening,
    h::T,
    primary::Vector{Int},
    weights::Vector{T},
    geometry,
    budget,
) where {D,T}
    scale, law = _ionizing_es_product_rate_law(st, true)
    changes = Dict{Int,Vector{_IonizationResidenceChange}}()
    stays = Dict{Int,Vector{_IonizationStay}}()
    frames = NTuple{3,_IonizingESQ}[]
    velocities = NTuple{3,T}[]
    rates = _IonizingESQ[]
    products = Int[]
    Q = _exact_rational
    duration = Q(h)
    masses = map(factor -> Q(last(factor)), st.factors)
    used = Ref(0)
    for j = 1:last_donor
        weight = available[j]
        iszero(weight) && continue
        frame = _ionizing_es_product_velocity(st, events[j])
        velocity = map(x -> _from_exact(T, x), frame)
        all(isfinite, velocity) ||
            throw(ArgumentError("ballistic residence donor velocity cannot be represented"))
        origin = origins[j]
        position = _ionizing_es_product_position(
            st.inner.g,
            origin,
            opening,
            frame,
            masses,
            geometry.periods,
            geometry.strides,
        )
        push!(frames, frame)
        push!(velocities, velocity)
        push!(rates, scale * weight)
        push!(products, j)
        _ionizing_es_residence_changes!(
            changes,
            stays,
            st.inner.g,
            geometry,
            position,
            frame,
            duration,
            length(products),
            used,
            budget,
        )
    end
    for rows in values(changes)
        sort!(rows; by = row -> (row.time, row.target, row.entering))
    end
    threshold = 2Q(st.E_iz) / Q(st.factors[1][2])
    samples = _IonizationResidenceSample{T}[]
    cells = _IonizationProductResidence{T}(primary, changes, samples, stays)
    bounds = _ionization_target_bounds(threshold, law, frames, rates)
    for (cell, visits) in stays, stay in visits
        _add_ionization_limit!(T, bounds, cell, stay.target, stay.duration)
    end
    return _IonizationProductBatch(
        frames,
        velocities,
        rates,
        threshold,
        law,
        _IonizingESQ[],
        Int[],
        products,
        cells,
        bounds,
        scale,
        weights,
    )
end

function _ionizing_es_residence_open(
    st::IonizingElectrostaticPIC{D,T},
    stock,
    electrons::ParticleSet{D,T},
    h,
) where {D,T}
    rec = st.recombination
    transport = rec.transport
    transport isa _IonizingESBallisticProducts{D,T} ||
        throw(ArgumentError("ballistic residence requires the original donor phase"))
    g = st.inner.g
    geometry = _ionizing_es_residence_geometry(g)
    primary = map(eachindex(electrons.weight)) do p
        position = map(x -> x[p], electrons.x)
        return _ionizing_es_residence_cell(g, geometry, position)
    end
    return _ionizing_es_residence_batch(
        st,
        stock.available,
        rec.events,
        transport.origins,
        length(rec.events),
        transport.elapsed,
        h,
        primary,
        electrons.weight,
        geometry,
        stock.residence_budget,
    )
end

function _ionizing_es_residence_donor(active, total, draw, ::Type{T}) where {T}
    length(active) == 1 && return first(keys(active)), nothing
    value = draw()::T
    0 <= value < 1 || throw(ArgumentError("ballistic residence donor draw is outside its support"))
    threshold = _exact_rational(value) * total
    cumulative = zero(_IonizingESQ)
    for target in sort!(collect(keys(active)))
        cumulative += active[target]
        threshold < cumulative && return target, value
    end
    throw(ArgumentError("ballistic residence donor draw did not resolve"))
end

function _ionizing_es_residence_event(
    batch::_IonizationProductBatch{T,C,_IonizationProductResidence{T}},
    velocity,
    cell,
    draw,
) where {T,C}
    changes = get(batch.cells.changes, cell, nothing)
    changes === nothing && return nothing
    Q = _exact_rational
    v = map(Q, velocity)
    rates = Dict{Int,_IonizingESQ}()
    active = Dict{Int,_IonizingESQ}()
    left = total = exposure = zero(_IonizingESQ)
    threshold = nothing
    clock_draw = zero(T)
    for change in changes
        right = change.time
        if right > left && !iszero(total)
            if threshold === nothing
                clock_draw = draw()::T
                0 <= clock_draw < 1 ||
                    throw(ArgumentError("ballistic residence clock draw is outside its support"))
                threshold = Q(-log1p(-clock_draw))
            end
            endpoint = exposure + (right - left) * total
            # A threshold at a tie belongs to the next nonzero-rate interval.
            if threshold < endpoint
                time = left + (threshold - exposure) / total
                target, donor_draw = _ionizing_es_residence_donor(active, total, draw, T)
                sample = _IonizationResidenceSample{T}((clock_draw, donor_draw, time))
                return (; target, sample)
            end
            exposure = endpoint
        end
        left = right
        if change.entering
            hazard = get!(
                () -> _ionization_velocity_hazard(batch, v, change.target),
                rates,
                change.target,
            )
            if !iszero(hazard)
                active[change.target] = hazard
                total += hazard
            end
        else
            total -= pop!(active, change.target, zero(total))
        end
    end
    isempty(active) && iszero(total) ||
        throw(ArgumentError("ballistic residence closed with active donor hazards"))
    return nothing
end

# An electron surely stays whole if its exposure to the atoms of its cell cannot reach its clock.
function _ionizing_es_residence_choice(
    batch::_IonizationProductBatch{T,C,_IonizationProductResidence{T}},
    velocity,
    cell,
    rng,
) where {T,C}
    stays = get(batch.cells.stays, cell, nothing)
    stays === nothing && return _ionization_unhurt(T)
    bounds, v = batch.bounds, map(_enclose, velocity)
    drawn, draw, clock, exposure = false, zero(T), 0.0, _NO_HAZARD
    for (target, duration) in stays
        hazard = _bounded_hazard(T, bounds, v, bounds.velocities[target], bounds.rates[target])
        _surely_zero(hazard) && continue
        exposure += hazard * duration
        if !drawn && hazard.lower > 0
            drawn, draw = true, rand(rng, T)
            clock = _enclose(-log1p(-draw)).lower
            clock >= _ionization_limit(bounds, v, cell).upper &&
                return _IonizationChoice{T}(true, false, true, draw)
        end
    end
    _surely_zero(exposure) && return _ionization_unhurt(T)
    return _IonizationChoice{T}(drawn && clock >= exposure.upper, false, drawn, draw)
end

function _ionization_select_target!(
    batch::_IonizationProductBatch{T,C,_IonizationProductResidence{T}},
    velocity,
    me,
    Eiz,
    rate,
    dt,
    rng,
    p,
) where {T,C}
    cell = batch.cells.primary[p]
    choice = _ionizing_es_residence_choice(batch, velocity, cell, rng)
    choice.certain && return false
    taken = Ref(!choice.drawn)
    function draw()
        taken[] && return rand(rng, T)
        taken[] = true
        return choice.draw
    end
    hit = _ionizing_es_residence_event(batch, velocity, cell, draw)
    hit === nothing && return false
    push!(batch.targets, hit.target)
    push!(batch.cells.samples, hit.sample)
    _ionization_spend!(batch, hit.target, p)
    return true
end
