const _IonizingESQ = Rational{BigInt}
const _IonizingESExchange = @NamedTuple{
    events::Int,
    neutral::_IonizingESQ,
    binding::_IonizingESQ,
    kinetic_loss::_IonizingESQ,
    birth_phase_energy::_IonizingESQ,
    field_rounding::_IonizingESQ,
    recoil::NTuple{3,_IonizingESQ},
    birth_phase_momentum::NTuple{3,_IonizingESQ},
}

function _zero_ionizing_es_exchange()
    z = zero(_IonizingESQ)
    return (
        events = 0,
        neutral = z,
        binding = z,
        kinetic_loss = z,
        birth_phase_energy = z,
        field_rounding = z,
        recoil = (z, z, z),
        birth_phase_momentum = (z, z, z),
    )
end

function _add_ionizing_es_exchange(a::_IonizingESExchange, b::_IonizingESExchange)
    return (
        events = Base.checked_add(a.events, b.events),
        neutral = a.neutral + b.neutral,
        binding = a.binding + b.binding,
        kinetic_loss = a.kinetic_loss + b.kinetic_loss,
        birth_phase_energy = a.birth_phase_energy + b.birth_phase_energy,
        field_rounding = a.field_rounding + b.field_rounding,
        recoil = map(+, a.recoil, b.recoil),
        birth_phase_momentum = map(+, a.birth_phase_momentum, b.birth_phase_momentum),
    )
end

"""
    IonizingElectrostaticPIC(g, species; neutral_inventory, cross_section, E_iz, rng)

Periodic nonrelativistic electrostatic PIC with electron-impact ionization and a
finite, spatially mixed reservoir of cold stationary neutrals. Weights count
particles in the solver's normalized units. The two ordered `Vector`-backed
populations have opposite charges and initially globally distinct positive ids.
`cross_section` is a nonnegative constant in the corresponding length units,
`E_iz` is the nonnegative binding energy per event, and `rng` is a detached
`Random.Xoshiro`. Call `init!` with physical initial velocities.

The field-first split samples from the electron's new-position carried-half
velocity using the neutral density at the start of the reaction batch. Each
accepted event consumes its actual macro weight. An overdraw rejects the whole
step including its random draws, so the caller can try a shorter interval.
Co-located opposite-charge newborns are physically cold at birth. After
redeposition they are back-primed into the carried velocity phase from the
actual endpoint field, before publication. The source is a first-order split.
"""
mutable struct IonizingElectrostaticPIC{D,T,S<:ElectrostaticPIC{D,T}}
    const inner::S
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const factors::NTuple{2,Tuple{T,T}}
    const initial_neutral::_IonizingESQ
    const cross_section::T
    const E_iz::T
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    time::T
    step::Int
    initial_counts::NTuple{2,Int}
    initial_nextid::UInt64
    nextid::UInt64
    last::_IonizingESExchange
    total::_IonizingESExchange
end

function _ionizing_es_population_types(species, grid::FourierGrid{D,T}) where {D,T}
    _espic_validate_collection_type(species, grid)
    length(species) == 2 ||
        throw(ArgumentError("ionizing ES requires electron and ion populations"))
    all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("ionizing ES growth requires ordinary Vector particle storage"))
    return nothing
end

function _ionizing_es_factors(species)
    e, i = species
    e.q < 0 && i.q == -e.q ||
        throw(ArgumentError("ionizing ES requires opposite electron and ion charges"))
    return ((e.q, e.m), (i.q, i.m))
end

function _ionizing_es_first_id(eids, iids)
    ids = Set{UInt64}()
    high = zero(UInt64)
    for list in (eids, iids), id in list
        0 < id < typemax(UInt64) && !(id in ids) ||
            throw(ArgumentError("ionizing ES initial ids must be positive, unique and reservable"))
        push!(ids, id)
        high = max(high, id)
    end
    return high + one(UInt64)
end

function IonizingElectrostaticPIC(
    g::FourierGrid{D,T},
    species::AbstractVector;
    neutral_inventory::Real,
    cross_section::Real,
    E_iz::Real,
    rng::Random.Xoshiro,
) where {D,T}
    _validate_collisional_espic_mode()
    _ionizing_es_population_types(species, g)
    populations = Vector{_ElectrostaticHostParticle{D,T}}(species)
    inner = ElectrostaticPIC(g, populations)
    factors = _ionizing_es_factors(populations)
    neutral = _require_finite_nonnegative_real("neutral_inventory", neutral_inventory, T)
    σ = _require_finite_nonnegative_real("cross_section", cross_section, T)
    binding = _require_finite_nonnegative_real("E_iz", E_iz, T)
    (iszero(neutral_inventory) || !iszero(neutral)) &&
        (iszero(cross_section) || !iszero(σ)) &&
        (iszero(E_iz) || !iszero(binding)) ||
        throw(ArgumentError("positive ionization inputs must survive conversion"))
    _validate_collisional_rng(rng)
    counts = (nparticles(populations[1]), nparticles(populations[2]))
    firstid = _ionizing_es_first_id(populations[1].id, populations[2].id)
    empty_exchange = _zero_ionizing_es_exchange()
    st = IonizingElectrostaticPIC(
        inner,
        populations,
        factors,
        _exact_rational(neutral),
        σ,
        binding,
        deepcopy(rng),
        deepcopy(rng),
        Threads.Atomic{Bool}(false),
        false,
        zero(T),
        0,
        counts,
        firstid,
        firstid,
        empty_exchange,
        empty_exchange,
    )
    _ionizing_es_validate_binding(st, species)
    return st
end

function _ionizing_es_acquire!(st::IonizingElectrostaticPIC)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("ionizing ES already has an active operation"))
    return nothing
end

function _ionizing_es_validate_binding(st::IonizingElectrostaticPIC, species; values = true)
    es = st.inner
    _validate_collisional_espic_mode()
    _ionizing_es_population_types(species, es.g)
    all(a -> species[a] === st.species[a], 1:2) ||
        throw(ArgumentError("ionizing ES owns the original ordered populations"))
    _espic_validate_owner_types(_espic_collection(es), st.species)
    _particle_sets_mightalias(st.species[1], st.species[2], _particle_backing_mightalias) &&
        throw(ArgumentError("ionizing ES growth requires independent population backing"))
    for ps in st.species, a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        _require_collisional_espic_metadata_independent(a, es.g)
    end
    if values
        _ionizing_es_factors(species) == st.factors ||
            throw(ArgumentError("ionizing ES charges and masses are fixed"))
        all(ps -> all(w -> isfinite(w) && w > 0, ps.weight), species) ||
            throw(ArgumentError("ionizing ES particle weights must be finite and positive"))
        charges = _espic_validate_species(es, st.species)
        iszero(charges.net) ||
            throw(ArgumentError("ionizing ES requires exact total charge neutrality"))
        _ionizing_es_history(
            st.species[1], st.species[2], st.initial_counts, st.initial_nextid,
            st.nextid, st.total.events, st.total.neutral,
        )
        _validate_collisional_rng(st.rng)
    else
        _espic_validate_storage(es, st.species)
    end
    return nothing
end

function _ionizing_es_pairs_after(first::UInt64, events::Int)
    first > 0 && events >= 0 && UInt64(events) <= (typemax(UInt64) - first) ÷ 2 ||
        throw(ArgumentError("ionizing ES global pair id space is exhausted"))
    return first + 2UInt64(events)
end

function _ionizing_es_history(e, i, counts, first, next, events, neutral)
    ne, ni = counts
    (ne >= 0 && ni >= 0) || throw(ArgumentError("ionizing ES initial counts must be nonnegative"))
    next == _ionizing_es_pairs_after(first, events) &&
        length(e.id) >= ne && length(i.id) >= ni &&
        length(e.id) - ne == length(i.id) - ni == events ||
        throw(ArgumentError("ionizing ES counts or global id high-water mark differ"))
    initial_first = _ionizing_es_first_id(view(e.id, 1:ne), view(i.id, 1:ni))
    initial_first == first || throw(ArgumentError("ionizing ES seed id range changed"))
    for k = 1:events
        id = first + 2UInt64(k - 1)
        e.id[ne+k] == id && i.id[ni+k] == id + one(UInt64) &&
            isequal(e.weight[ne+k], i.weight[ni+k]) ||
            throw(ArgumentError("ionizing ES birth pairs lost ids or equal macro weights"))
    end
    _exact_float_sum(view(e.weight, ne+1:length(e.weight))) == neutral ||
        throw(ArgumentError("ionizing ES neutral debit differs from actual newborn weights"))
    return nothing
end

function _ionizing_es_boundary(st::IonizingElectrostaticPIC)
    es = st.inner
    st.initialized && _espic_collection(es).initialized[] ||
        throw(ArgumentError("initialize ionizing ES before use"))
    _espic_require_bound_species(_espic_collection(es), st.species)
    _validate_ionizing_es_clock(st.time, st.step, es.primed[], es.last_dt[])
    all(a -> all(isfinite, a), (es.E..., es.ne)) ||
        throw(ArgumentError("ionizing ES completed fields must be finite"))
    0 <= st.total.neutral <= st.initial_neutral ||
        throw(ArgumentError("ionizing ES neutral inventory is out of range"))
    return nothing
end

function _validate_ionizing_es_clock(time::T, step::Int, primed::Bool, last_dt::T) where {T}
    _validate_checkpoint_clock_state((; time, step), T)
    (
        step == 0 ? iszero(time) && !primed && iszero(last_dt) :
        time > 0 && primed && 2floatmin(T) <= last_dt <= time
    ) || throw(ArgumentError("ionizing ES source clock and carried velocity phase differ"))
    return nothing
end

function init!(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_acquire!(st)
    try
        st.initialized &&
            throw(ArgumentError("ionizing ES already has an initial or restored phase"))
        _ionizing_es_validate_binding(st, species)
        sizehint!(_espic_collection(st.inner).owners, 2; shrink = false)
        init_espic!(st.inner, st.species)
        st.initialized = true
        return st
    finally
        st.busy[] = false
    end
end

function _ionizing_es_birth_tail(ps::ParticleSet{D,T}, n) where {D,T}
    rows = n+1:length(ps.weight)
    pick(a) = view(a, rows)
    return ParticleSet{D,T}(
        map(pick, ps.x), map(pick, ps.v), pick(ps.weight), pick(ps.id), pick(ps.tag), ps.q, ps.m,
    )
end

function _prime_ionizing_es_births!(es, work, newborn::ParticleSet{D,T}, h) where {D,T}
    _resize_espic_particle_workspaces!(es, nparticles(newborn))
    gather_vector!(es.Ep, work.E, newborn, es.g, CIC())
    factor = _validated_boris_factor(newborn)
    half = h / 2
    _espic_prime!(newborn, es.Ep, half, factor, half * _boris_native_factor(factor), Val(true))
    _require_finite_particle_velocities(newborn, "ionizing ES birth priming")
    return nothing
end

_ionizing_es_field_energy(fields, g) =
    _field_square_sum_exact(fields) * prod(_exact_rational, g.dx) / 2

mutable struct _IonizingESCooling
    kinetic_loss::_IonizingESQ
    recoil::NTuple{3,_IonizingESQ}
end

function _record_ionization_cooling!(receipt::_IonizingESCooling, before, after, mass, weight)
    factor = _exact_rational(mass) * _exact_rational(weight)
    old, cooled = map(_exact_rational, before), map(_exact_rational, after)
    recoil = ntuple(d -> factor * (old[d] - cooled[d]), 3)
    receipt.kinetic_loss += sum(d -> recoil[d] * (old[d] + cooled[d]), 1:3) / 2
    receipt.recoil = map(+, receipt.recoil, recoil)
    return nothing
end

function _ionizing_es_react!(st::IonizingElectrostaticPIC{D,T}, work, h, rate) where {D,T}
    e, i = work.staged
    ne, ni = nparticles(e), nparticles(i)
    z = zero(_IonizingESQ)
    cooling = _IonizingESCooling(z, (z, z, z))
    # The primitive allocates ids per population. These temporary ranges remain
    # private and are replaced with adjacent globally unique pairs before commit.
    nb = _ionize_mcc_batch!(
        cooling,
        e,
        i,
        h,
        rate,
        st.E_iz,
        zero(T),
        one(T),
        (zero(T), zero(T), zero(T)),
        Ref(st.nextid),
        Ref(st.nextid),
        st.candidate_rng,
    )
    nb == 0 && return _zero_ionizing_es_exchange(), st.nextid
    newborn_e = _ionizing_es_birth_tail(e, ne)
    newborn_i = _ionizing_es_birth_tail(i, ni)
    consumed = _exact_float_sum(newborn_e.weight)
    consumed <= st.initial_neutral - st.total.neutral ||
        throw(ArgumentError("ionization batch exceeds the remaining neutral inventory"))
    nextid = _ionizing_es_pairs_after(st.nextid, nb)
    for k = 1:nb
        id = st.nextid + 2UInt64(k - 1)
        newborn_e.id[k], newborn_i.id[k] = id, id + one(UInt64)
    end
    # The cold, stationary births add no physical kinetic energy or momentum.
    # The reaction ledger visits only changed primaries, before velocity priming.
    es = st.inner
    old_field = _ionizing_es_field_energy(work.E, es.g)
    _espic_collection_fields!(es, work.staged)
    field_rounding = _ionizing_es_field_energy(work.E, es.g) - old_field
    newborns = (newborn_e, newborn_i)
    for newborn in newborns
        _prime_ionizing_es_births!(es, work, newborn, h)
    end
    return (
        events = nb,
        neutral = consumed,
        binding = _exact_rational(st.E_iz) * consumed,
        kinetic_loss = cooling.kinetic_loss,
        birth_phase_energy = _kinetic_energy_rational(newborns),
        field_rounding = field_rounding,
        recoil = cooling.recoil,
        birth_phase_momentum = _momentum_rational(newborns),
    ), nextid
end

function _ionizing_es_publish_growth!(st::IonizingElectrostaticPIC, work)
    for (ps, staged) in zip(st.species, work.staged)
        growth = nparticles(staged) - nparticles(ps)
        _validate_particle_growth(ps, growth, "ionizing ES destination")
    end
    for (ps, staged) in zip(st.species, work.staged)
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            sizehint!(a, nparticles(staged); shrink = false)
        end
    end
    # Reserve both complete destinations before the canonical in-place copies.
    for (ps, staged) in zip(st.species, work.staged)
        _restore_checkpoint_particles!(ps, _checkpoint_particle_state(staged))
    end
    return nothing
end

function step!(st::IonizingElectrostaticPIC{D,T}, species::AbstractVector, dt::Real) where {D,T}
    h = _require_resolved_dt("ionizing ES step", _validated_nonnegative_dt(T, dt))
    iszero(h) && !iszero(dt) && throw(ArgumentError("ionizing ES dt must survive conversion"))
    _ionizing_es_acquire!(st)
    try
        _ionizing_es_validate_binding(st, species)
        _ionizing_es_boundary(st)
        iszero(h) && return st
        time, step = _validated_step_clock(st.time, st.step, h)
        time > st.time || throw(ArgumentError("ionizing ES clock cannot advance"))
        es = st.inner
        remaining = st.initial_neutral - st.total.neutral
        active = !iszero(remaining) && !iszero(st.cross_section) && nparticles(st.species[1]) > 0
        rate = zero(T)
        if active
            rate_exact = _exact_rational(st.cross_section) * remaining / prod(_exact_rational, es.g.L)
            rate = _from_exact(T, rate_exact)
            isfinite(rate) && rate > 0 ||
                throw(ArgumentError("ionizing ES collision rate must remain finite and represented"))
        end
        work = _espic_collection(es)
        _espic_collection_advance_candidate!(es, st.species, work, h)
        last, next = if active
            copy!(st.candidate_rng, st.rng)
            _ionizing_es_react!(st, work, h, rate)
        else
            (_zero_ionizing_es_exchange(), st.nextid)
        end
        total = iszero(last.events) ? st.total : _add_ionizing_es_exchange(st.total, last)
        if last.events > 0
            _ionizing_es_publish_growth!(st, work)
            _espic_publish_fields!(es, work)
            es.primed[], es.last_dt[] = true, h
        else
            _espic_collection_publish!(es, st.species, work, h)
        end
        active && copy!(st.rng, st.candidate_rng)
        st.time, st.step, st.nextid = time, step, next
        st.last, st.total = last, total
        return st
    finally
        st.busy[] = false
    end
end

function electrostatic_diagnostics(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_acquire!(st)
    try
        _ionizing_es_validate_binding(st, species)
        _ionizing_es_boundary(st)
        return merge(
            electrostatic_diagnostics(st.inner, st.species),
            (
                time = st.time,
                step = st.step,
                neutral_remaining = st.initial_neutral - st.total.neutral,
                nextid = st.nextid,
                last_ionization = deepcopy(st.last),
                total_ionization = deepcopy(st.total),
            ),
        )
    finally
        st.busy[] = false
    end
end
