const _IonizingESProductMoments = @NamedTuple{
    mass::_IonizingESQ,
    energy::_IonizingESQ,
    momentum::NTuple{3,_IonizingESQ},
}
const _IonizingESProductReplay{T} = @NamedTuple{
    available::Vector{_IonizingESQ},
    velocities::Vector{NTuple{3,T}},
    last_stock::_IonizingESProductMoments,
    total_stock::_IonizingESProductMoments,
    last_bath_work::_IonizingESQ,
    bath_work::_IonizingESQ,
}

function _ionizing_es_replay_products(st::IonizingElectrostaticPIC{D,T}, phase, record) where {D,T}
    uses, events, births = record.product_uses, record.events, record.births
    uses isa Vector{_IonizingESProductUse{T}} && length(uses) == length(births) ||
        throw(ArgumentError("neutral product checkpoint source rows differ from charged births"))
    Q = _exact_rational
    z = zero(_IonizingESQ)
    available = map(event -> Q(event.debit), events)
    frames = map(event -> _ionizing_es_product_velocity(st, event), events)
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    me = st.factors[1][2]
    threshold = 2Q(st.E_iz) / Q(me)
    work = _IonizingESCooling(z, (z, z, z), z)
    last_work = _IonizingESCooling(z, (z, z, z), z)
    masses = (last = z, total = z)
    energies = (last = z, total = z)
    momenta = (last = (z, z, z), total = (z, z, z))
    first_last = length(births) - phase.last.events + 1
    velocities = Vector{NTuple{3,T}}(undef, phase.last.events)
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
        speed_squared = sum(abs2, map(-, map(Q, row.before), frame))
        speed_squared > threshold &&
            _ionization_target_coefficient(law, scale * available[j], speed_squared) !== nothing &&
            scale > 0 &&
            isequal(row.after, _ionization_primary_after(frame, row.before, me, st.E_iz, zero(T))) ||
            throw(ArgumentError("neutral product checkpoint target or primary cooling differs"))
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
    last_stock = (mass = masses.last, energy = energies.last, momentum = momenta.last)
    total_stock = (mass = masses.total, energy = energies.total, momentum = momenta.total)
    return (;
        available,
        velocities,
        last_stock,
        total_stock,
        last_bath_work = something(last_work.bath_work),
        bath_work = something(work.bath_work),
    )
end
