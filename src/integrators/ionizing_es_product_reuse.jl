function _ionizing_es_product_stock(
    g::FourierGrid{D,T},
    policy,
    rec,
    neutral,
    drift,
    streams,
    residence_budget,
) where {D,T}
    residence = policy === :ballistic_residence
    budget = if residence
        residence_budget isa Integer &&
            !(residence_budget isa Bool) &&
            1 <= residence_budget <= typemax(Int) ÷ 2 || throw(
            ArgumentError("ballistic residence requires a positive bounded residence_budget"),
        )
        Int(residence_budget)
    else
        residence_budget === nothing ||
            throw(ArgumentError("residence_budget requires ballistic residence product reuse"))
        0
    end
    policy === false && return nothing
    policy === true ||
        policy === :cell_local ||
        residence ||
        throw(ArgumentError("unsupported neutral product reuse policy"))
    rec isa _IonizingESPartialRecombination && rec.transport !== nothing || throw(
        ArgumentError("neutral product reuse requires ballistic unequal-weight recombination"),
    )
    iszero(neutral) && all(iszero, drift) && streams === nothing ||
        throw(ArgumentError("neutral product reuse requires a product-only ionization stock"))
    q = zero(_IonizingESQ)
    uses = if residence
        _IonizingESResidenceProductUse{D,T}[]
    elseif policy === true
        _IonizingESProductUse{T}[]
    else
        _IonizingESLocalProductUse{D,T}[]
    end
    return _IonizingESProductStock{T,eltype(uses)}(budget, _IonizingESQ[], uses, q, q)
end

_ionizing_es_residence(stock::_IonizingESProductStock) = stock.residence_budget > 0
_ionizing_es_cell_local(::_IonizingESProductStock{T,U}) where {T,U} = U !== _IonizingESProductUse{T}

function _ionizing_es_product_rate_law(st, local_stock::Bool)
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    return (local_stock ? scale * prod(st.inner.g.n) : scale), law
end

function _ionizing_es_product_velocity(st, event)
    Q = _exact_rational
    me, mi = map(factor -> Q(last(factor)), st.factors)
    momentum = _ionizing_es_product_momentum(
        map(Q, event.electron_velocity),
        map(Q, event.ion_velocity),
        me,
        mi,
    )
    return map(p -> p / (me + mi), momentum)
end

function _ionizing_es_product_batch(
    st::IonizingElectrostaticPIC{D,T},
    stock::_IonizingESProductStock{T},
    electrons::ParticleSet{D,T},
    h::T,
) where {D,T}
    if _ionizing_es_residence(stock)
        return _ionizing_es_residence_open(st, stock, electrons, h)
    end
    local_stock = _ionizing_es_cell_local(stock)
    scale, law = _ionizing_es_product_rate_law(st, local_stock)
    g = st.inner.g
    rec = st.recombination
    events = rec.events
    # The source opens after the staged charged drift, elastic scatter and
    # recombination. Advance older donor coordinates to the same sample time.
    local_phase = if local_stock
        transport = rec.transport
        transport isa _IonizingESBallisticProducts{D,T} ||
            throw(ArgumentError("cell-local neutral product reuse requires ballistic phase"))
        Q = _exact_rational
        (
            origins = transport.origins,
            elapsed = transport.elapsed + Q(h),
            masses = map(pair -> Q(last(pair)), st.factors),
            periods = map(Q, g.L),
            strides = _particle_cell_strides(g),
            cells = _IonizationProductCells(cell_index(electrons, g), Dict{Int,Vector{Int}}()),
        )
    else
        nothing
    end
    frames = NTuple{3,_IonizingESQ}[]
    velocities = NTuple{3,T}[]
    rates = _IonizingESQ[]
    products = Int[]
    for j in eachindex(stock.available)
        available = stock.available[j]
        iszero(available) && continue
        frame = _ionizing_es_product_velocity(st, events[j])
        velocity = map(x -> _from_exact(T, x), frame)
        all(isfinite, velocity) ||
            throw(ArgumentError("neutral product velocity cannot be represented for ionization"))
        push!(frames, frame)
        push!(velocities, velocity)
        push!(rates, scale * available)
        push!(products, j)
        if local_phase !== nothing
            phase = local_phase
            cell = _ionizing_es_product_source_cell(
                g,
                phase.origins[j],
                phase.elapsed,
                frame,
                phase.masses,
                phase.periods,
                phase.strides,
            )
            push!(get!(() -> Int[], phase.cells.targets, cell), length(products))
        end
    end
    threshold = 2 * _exact_rational(st.E_iz) / _exact_rational(st.factors[1][2])
    bounds = _ionization_target_bounds(threshold, law, frames, rates)
    if local_phase === nothing
        foreach(j -> _add_ionization_limit!(T, bounds, 1, j), eachindex(rates))
    else
        for (cell, targets) in local_phase.cells.targets, j in targets
            _add_ionization_limit!(T, bounds, cell, j)
        end
    end
    return _IonizationProductBatch(
        frames,
        velocities,
        rates,
        threshold,
        law,
        Vector{_IonizingESQ}(undef, length(products)),
        Int[],
        products,
        local_phase === nothing ? nothing : local_phase.cells,
        bounds,
        scale,
        electrons.weight,
    )
end

struct _IonizingESProductCooling{T}
    exchange::_IonizingESCooling
    velocities::Vector{Tuple{NTuple{3,T},NTuple{3,T}}}
end

function _record_ionization_cooling!(
    receipt::_IonizingESProductCooling,
    before,
    after,
    mass,
    weight,
    frame,
)
    _record_ionization_cooling!(receipt.exchange, before, after, mass, weight, frame)
    push!(receipt.velocities, (before, after))
    return nothing
end

function _ionizing_es_product_use(
    ::Type{_IonizingESProductUse{T}},
    product,
    before,
    after,
    newborn,
    batch,
    k,
) where {T}
    return (; product, before, after)
end

function _ionizing_es_product_use(
    ::Type{_IonizingESLocalProductUse{D,T}},
    product,
    before,
    after,
    newborn,
    batch,
    k,
) where {D,T}
    return (; product, before, after, position = map(x -> x[k], newborn.x))
end

function _ionizing_es_product_use(
    ::Type{_IonizingESResidenceProductUse{D,T}},
    product,
    before,
    after,
    newborn,
    batch,
    k,
) where {D,T}
    cells = batch.cells
    cells isa _IonizationProductResidence{T} ||
        throw(ArgumentError("ballistic residence product use is missing its interval sample"))
    return (
        product = product,
        before = before,
        after = after,
        position = map(x -> x[k], newborn.x),
        sample = cells.samples[k],
    )
end

function _ionizing_es_product_debits(
    st,
    batch::_IonizationProductBatch{T},
    newborn,
    cooling::_IonizingESProductCooling{T},
) where {T}
    weights = newborn.weight
    length(batch.targets) == length(weights) == length(cooling.velocities) ||
        throw(ArgumentError("neutral product reuse requires one source row per birth pair"))
    product_stock = st.product_stock
    available = copy(product_stock.available)
    uses = similar(product_stock.uses, length(weights))
    energy = zero(_IonizingESQ)
    momentum = (energy, energy, energy)
    for k in eachindex(uses)
        target = batch.targets[k]
        product = batch.products[target]
        weight = _exact_rational(weights[k])
        weight <= available[product] ||
            throw(ArgumentError("ionization batch exceeds the remaining neutral product weight"))
        available[product] -= weight
        before, after = cooling.velocities[k]
        uses[k] = _ionizing_es_product_use(eltype(uses), product, before, after, newborn, batch, k)
        bulk = _ionizing_es_bulk(st, weight, batch.frames[target])
        energy += bulk.energy
        momentum = map(+, momentum, bulk.momentum)
    end
    return (; available, uses), (; energy, momentum)
end

function _ionizing_es_prepare_product_update(
    stock::_IonizingESProductStock{T},
    debit,
    recent::Vector{_IonizingESPartialRecombinationEvent{T}},
    bath_work,
    births,
) where {T}
    available = if debit === nothing
        isempty(recent) ? stock.available : copy(stock.available)
    else
        debit.available
    end
    for product in recent
        push!(available, _exact_rational(product.debit))
    end
    uses = debit === nothing ? nothing : debit.uses
    added = uses === nothing ? 0 : length(uses)
    length(stock.uses) + added == births ||
        throw(ArgumentError("neutral product reuse lost its ionization provenance"))
    sizehint!(stock.uses, births; shrink = false)
    return (; stock, available, uses, bath_work, total_bath_work = stock.bath_work + bath_work)
end

function _ionizing_es_publish_product_update!(update)
    stock = update.stock
    update.uses === nothing || append!(stock.uses, update.uses)
    stock.available = update.available
    stock.last_bath_work = update.bath_work
    stock.bath_work = update.total_bath_work
    return nothing
end

_ionizing_es_remaining_neutral(st, ::Nothing, time = st.time) =
    _ionizing_es_neutral_supply(st, time) - st.total.neutral
_ionizing_es_remaining_neutral(st, stock::_IonizingESProductStock, time = st.time) =
    sum(stock.available; init = zero(_IonizingESQ))

function _ionizing_es_product_boundary(st, stock)
    rec = st.recombination
    length(stock.available) == length(rec.events) &&
        length(stock.uses) == st.total.events &&
        all(
            j -> 0 <= stock.available[j] <= _exact_rational(rec.events[j].debit),
            eachindex(stock.available),
        ) &&
        _ionizing_es_remaining_neutral(st, stock) + st.total.neutral == rec.total.neutral ||
        throw(ArgumentError("neutral product reuse phase disagrees with the reaction inventory"))
    return nothing
end

function _ionizing_es_product_inventory(st, stock::_IonizingESProductStock)
    zero_q = zero(_IonizingESQ)
    mass = energy = zero_q
    momentum = (zero_q, zero_q, zero_q)
    for (event, weight) in zip(st.recombination.events, stock.available)
        iszero(weight) && continue
        bulk = _ionizing_es_bulk(st, weight, _ionizing_es_product_velocity(st, event))
        mass += bulk.mass
        energy += bulk.energy
        momentum = map(+, momentum, bulk.momentum)
    end
    bulk_energy = iszero(mass) ? zero_q : sum(abs2, momentum) / (2mass)
    return (
        weight = _ionizing_es_remaining_neutral(st, stock),
        mass,
        momentum,
        energy,
        thermal_energy = energy - bulk_energy,
    )
end

include("ionizing_es_product_residence.jl")
