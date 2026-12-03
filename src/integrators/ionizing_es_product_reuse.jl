function _ionizing_es_product_stock(::Type{T}, rec, neutral, drift, streams) where {T}
    rec isa _IonizingESPartialRecombination && rec.transport !== nothing || throw(
        ArgumentError("neutral product reuse requires ballistic unequal-weight recombination"),
    )
    iszero(neutral) && all(iszero, drift) && streams === nothing ||
        throw(ArgumentError("neutral product reuse requires a product-only ionization stock"))
    q = zero(_IonizingESQ)
    return _IonizingESProductStock(_IonizingESQ[], _IonizingESProductUse{T}[], q, q)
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
) where {D,T}
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    events = st.recombination.events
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
    end
    threshold = 2 * _exact_rational(st.E_iz) / _exact_rational(st.factors[1][2])
    return _IonizationProductBatch(
        frames,
        velocities,
        rates,
        threshold,
        law,
        Vector{_IonizingESQ}(undef, length(products)),
        Int[],
        products,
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

function _ionizing_es_product_debits(
    st,
    batch::_IonizationProductBatch{T},
    weights,
    cooling::_IonizingESProductCooling{T},
) where {T}
    length(batch.targets) == length(weights) == length(cooling.velocities) ||
        throw(ArgumentError("neutral product reuse requires one source row per birth pair"))
    available = copy(st.product_stock.available)
    uses = Vector{_IonizingESProductUse{T}}(undef, length(weights))
    zero_q = zero(_IonizingESQ)
    mass = energy = zero_q
    momentum = (zero_q, zero_q, zero_q)
    for k in eachindex(uses)
        target = batch.targets[k]
        product = batch.products[target]
        weight = _exact_rational(weights[k])
        weight <= available[product] ||
            throw(ArgumentError("ionization batch exceeds the remaining neutral product weight"))
        available[product] -= weight
        before, after = cooling.velocities[k]
        uses[k] = (; product, before, after)
        bulk = _ionizing_es_bulk(st, weight, batch.frames[target])
        mass += bulk.mass
        energy += bulk.energy
        momentum = map(+, momentum, bulk.momentum)
    end
    return (; available, uses), (; mass, energy, momentum)
end

function _ionizing_es_prepare_product_update(
    stock::_IonizingESProductStock,
    debit,
    recombination,
    bath_work,
    births,
)
    recombination === nothing &&
        throw(ArgumentError("neutral product reuse lost its recombination candidate"))
    recent = recombination.removed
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

_ionizing_es_remaining_neutral(st, ::Nothing) = st.initial_neutral - st.total.neutral
_ionizing_es_remaining_neutral(st, stock::_IonizingESProductStock) =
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
