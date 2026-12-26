const _MIXED_PENCIL_RESERVOIR = "Distributed mixed Hall reservoirs"
const _MIXED_PENCIL_RESERVOIR_POLICY = :represented_face_flux_xoshiro_by_particle_id_v1
const _MIXED_PENCIL_PROFILED_RESERVOIR_POLICY =
    :profiled_face_flux_inverse_exposure_xoshiro_by_particle_id_v1
const _MIXED_PENCIL_RESERVOIR_STREAM = UInt64(0x4850494342495254)

_mixed_pencil_flux_profile(::Nothing) = nothing

function _mixed_pencil_flux_values(input, label)
    values = Vector{Rational{BigInt}}(undef, length(input))
    for (i, value) in enumerate(input)
        value isa Union{Integer,Rational,Float16,Float32,Float64} &&
            isfinite(value) &&
            HybridPlasmaPIC._stored_nonnegative(value) || throw(
            ArgumentError("mixed Hall source flux profile $label must be finite and nonnegative"),
        )
        values[i] = HybridPlasmaPIC._exact_rational(value)
    end
    return values
end

function _mixed_pencil_flux_profile(spec)
    spec isa NamedTuple &&
        length(spec) == 2 &&
        haskey(spec, :times) &&
        haskey(spec, :multipliers) ||
        throw(ArgumentError("mixed Hall source flux profile requires times and multipliers"))
    times, multipliers = spec.times, spec.multipliers
    times isa Union{Tuple,AbstractVector} &&
        multipliers isa Union{Tuple,AbstractVector} &&
        length(times) >= 2 &&
        length(multipliers) == length(times) - 1 || throw(
        ArgumentError("mixed Hall source flux profile needs one multiplier per knot interval"),
    )
    knots = _mixed_pencil_flux_values(times, "times")
    gains = _mixed_pencil_flux_values(multipliers, "multipliers")
    prefix = zeros(Rational{BigInt}, length(knots))
    for i in eachindex(gains)
        width = knots[i+1] - knots[i]
        width > 0 ||
            throw(ArgumentError("mixed Hall source flux profile times must strictly increase"))
        prefix[i+1] = prefix[i] + width * gains[i]
    end
    return (times = knots, multipliers = gains, prefix = prefix)
end

_mixed_pencil_flux_profiles(::Nothing, n) = nothing
function _mixed_pencil_flux_profiles(spec, n)
    spec isa Union{Tuple,AbstractVector} &&
        length(spec) == n &&
        all(pair -> pair isa Tuple && length(pair) == 2, spec) ||
        throw(ArgumentError("mixed Hall source flux profiles require two face entries per species"))
    profiles = Tuple(_mixed_pencil_flux_profile(face) for pair in spec for face in pair)
    return all(isnothing, profiles) ? nothing : profiles
end

function _mixed_pencil_flux_exposure(profile, time)
    i = searchsortedlast(profile.times, time)
    i == 0 && return zero(time)
    i == length(profile.times) && return profile.prefix[i]
    return profile.prefix[i] + (time - profile.times[i]) * profile.multipliers[i]
end

_mixed_pencil_profiled_reservoir(config) = haskey(config, :flux_profiles)

function _mixed_pencil_reservoir_cumulative(config, slot, elapsed)
    rate = config.rates[slot]
    profiles = get(config, :flux_profiles, nothing)
    profile = profiles === nothing ? nothing : profiles[slot]
    return profile === nothing ? elapsed * rate :
           _mixed_pencil_flux_exposure(profile, elapsed) * rate
end

_mixed_pencil_flux_window(::Nothing, opening, closing) = nothing
function _mixed_pencil_flux_window(profile, opening, closing)
    before = _mixed_pencil_flux_exposure(profile, opening)
    exposure = _mixed_pencil_flux_exposure(profile, closing) - before
    return (; before, exposure, closing)
end

function _mixed_pencil_flux_birth_age(profile, window, draw, duration)
    window.exposure > 0 ||
        throw(ArgumentError("mixed Hall profiled birth requires positive interval exposure"))
    target = window.before + (1 - HybridPlasmaPIC._exact_rational(draw)) * window.exposure
    # The first prefix at the target is the end of a positive interval.
    # At a flat-prefix tie this selects the earliest physical birth time.
    interval = searchsortedfirst(profile.prefix, target) - 1
    birth =
        profile.times[interval] +
        (target - profile.prefix[interval]) / profile.multipliers[interval]
    age = window.closing - birth
    0 <= age < duration ||
        throw(ArgumentError("mixed Hall profiled birth is outside its accepted source interval"))
    return age
end

function _mixed_pencil_reservoir_configuration(
    op::DistributedMixedShockOperators{D,T},
    species;
    sources = nothing,
    source_flux_profiles = nothing,
    namespaces = nothing,
    reservoir_seed = nothing,
    max_births = nothing,
    max_particles = nothing,
    max_draws = nothing,
    ion_boundary = nothing,
) where {D,T}
    (config,) = _agree_configuration(op.comm, _MIXED_PENCIL_RESERVOIR) do
        if sources === nothing
            all(
                isnothing,
                (
                    source_flux_profiles,
                    namespaces,
                    reservoir_seed,
                    max_births,
                    max_particles,
                    max_draws,
                ),
            ) || throw(ArgumentError("mixed Hall ion reservoir controls require sources"))
            return (nothing,)
        end
        ns = length(species)
        ns > 0 || throw(ArgumentError("mixed Hall reservoirs require at least one ion species"))
        all(
            ps ->
                ps isa HybridPlasmaPIC.ParticleSet{D,T} &&
                    isfinite(ps.q) &&
                    HybridPlasmaPIC._stored_positive(ps.q),
            species,
        ) || throw(
            ArgumentError("mixed Hall reservoirs require positive grid-precision ion charges"),
        )
        sources isa Union{Tuple,AbstractVector} &&
            length(sources) == ns &&
            all(pair -> pair isa NTuple{2,HybridPlasmaPIC.OpenHallReservoir{T}}, sources) ||
            throw(
                ArgumentError(
                    "mixed Hall reservoirs require two grid-precision sources per species",
                ),
            )
        reservoir_seed isa Integer || throw(
            ArgumentError("mixed Hall reservoirs require a nonnegative UInt64-sized seed"),
        )
        seed = HybridPlasmaPIC._nonnegative_uint64("reservoir_seed", reservoir_seed)
        names = namespaces === nothing ? ntuple(s -> s - 1, ns) : namespaces
        names isa Union{Tuple,AbstractVector} &&
            length(names) == ns &&
            all(x -> x isa Integer, names) || throw(
            ArgumentError("mixed Hall reservoirs require one integer namespace per species"),
        )
        ids = Tuple(HybridPlasmaPIC._particle_species(name) for name in names)
        allunique(ids) ||
            throw(ArgumentError("mixed Hall reservoir species namespaces must be distinct"))
        records = Tuple(sources)
        exact = HybridPlasmaPIC._exact_rational
        rate = HybridPlasmaPIC._open_hall_birth_rate
        area = prod(exact, Base.tail(op.L))
        rates = Tuple(
            rate(record, HybridPlasmaPIC._open_hall_source(record), area) for
            pair in records for record in pair
        )
        if ion_boundary !== nothing
            for (slot, flux) in enumerate(rates)
                side = isodd(slot) ? 1 : 2
                _mixed_pencil_ion_face_is_absorbing(ion_boundary, side) ||
                    iszero(flux) ||
                    throw(
                        ArgumentError(
                            "mixed Hall reflecting or sheathed ion face requires zero injector rate",
                        ),
                    )
            end
        end
        profiles = _mixed_pencil_flux_profiles(source_flux_profiles, ns)
        limit = HybridPlasmaPIC._open_hall_limit
        record = (
            policy = _MIXED_PENCIL_RESERVOIR_POLICY,
            sources = records,
            namespaces = ids,
            rates = rates,
            seed = seed,
            max_births = limit("max_births", max_births),
            max_particles = limit("max_particles", max_particles),
            max_draws = limit("max_draws", max_draws),
            runtime = HybridPlasmaPIC._collisional_runtime(),
        )
        profiles === nothing && return (record,)
        profiled = merge(
            record,
            (policy = _MIXED_PENCIL_PROFILED_RESERVOIR_POLICY, flux_profiles = profiles),
        )
        return (profiled,)
    end
    return config
end

@inline function _mixed_pencil_reservoir_id_owner(id::UInt64, ranks::Int)
    return Int(mod(HybridPlasmaPIC._mix64(id), UInt64(ranks))) + 1
end

# Only provenance IDs travel to validation owners. No rank accumulates the
# global particle records, and ID routing does not change their physical owner.
function _mixed_pencil_reservoir_ids(config, species, op)
    id_mask = HybridPlasmaPIC._PARTICLE_ID_MAX_INDEX
    shift = HybridPlasmaPIC._PARTICLE_ID_INDEX_BITS
    context, comm = _MIXED_PENCIL_RESERVOIR, op.comm
    ranks = Int(MPI.Comm_size(comm))
    ns = length(config.namespaces)
    outgoing, local_inventory =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "particle ID preparation") do
            length(species) == ns ||
                throw(ArgumentError("mixed Hall reservoir population count changed"))
            packets = [UInt64[] for _ = 1:ranks]
            high = zeros(UInt64, ns)
            count = BigInt(0)
            for (s, ps) in enumerate(species)
                count += length(ps.id)
                count <= config.max_particles ||
                    throw(ArgumentError("mixed Hall reservoir rank already exceeds max_particles"))
                for id in ps.id
                    index = id & id_mask
                    id >> shift == config.namespaces[s] && index != 0 || throw(
                        ArgumentError(
                            "mixed Hall reservoir seed ID is outside its species namespace",
                        ),
                    )
                    high[s] = max(high[s], index)
                    push!(packets[_mixed_pencil_reservoir_id_owner(id, ranks)], id)
                end
            end
            encoded = map(packets) do packet
                isempty(packet) ? UInt8[] : HybridPlasmaPIC._serialize_mpi_payload(packet)
            end
            return encoded, (high = Tuple(high), count = count)
        end
    empty = (high = ntuple(_ -> zero(UInt64), ns), count = BigInt(0))
    add(a, b) = (high = map(max, a.high, b.high), count = a.count + b.count)
    inventory =
        _pencil_exact_sum(comm, context, "local ID inventory", "global ID inventory", empty, add) do
            local_inventory
        end
    inventory.count <= config.max_particles ||
        throw(ArgumentError("mixed Hall reservoir global count exceeds max_particles"))
    incoming = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "global particle ID uniqueness") do
        own = Int(MPI.Comm_rank(comm)) + 1
        seen = Set{UInt64}()
        for packet in incoming
            isempty(packet) && continue
            ids = HybridPlasmaPIC._deserialize_mpi_payload(Vector{UInt64}, packet)
            for id in ids
                _mixed_pencil_reservoir_id_owner(id, ranks) == own && !(id in seen) || throw(
                    ArgumentError("mixed Hall reservoir requires globally unique provenance IDs"),
                )
                push!(seen, id)
            end
        end
    end
    return inventory
end

_mixed_pencil_reservoir_initial(::Nothing, species, op) = nothing
function _mixed_pencil_reservoir_initial(config, species, op)
    inventory = _mixed_pencil_reservoir_ids(config, species, op)
    first = map(i -> i + UInt64(1), inventory.high)
    zero_q = zero(Rational{BigInt})
    return (
        alpha = map(_ -> zero_q, config.rates),
        next_index = first,
        initial_next_index = first,
        elapsed = zero_q,
    )
end

function _mixed_pencil_reservoir_validate_phase(config, phase)
    ns = length(config.namespaces)
    max_next = HybridPlasmaPIC._PARTICLE_ID_MAX_INDEX + UInt64(1)
    Q = Rational{BigInt}
    phase isa NamedTuple &&
        keys(phase) == (:alpha, :next_index, :initial_next_index, :elapsed) &&
        phase.alpha isa NTuple{2ns,Q} &&
        phase.next_index isa NTuple{ns,UInt64} &&
        phase.initial_next_index isa NTuple{ns,UInt64} &&
        phase.elapsed isa Q || throw(ArgumentError("mixed Hall reservoir phase layout differs"))
    HybridPlasmaPIC._open_hall_finite_scalars((phase.alpha..., phase.elapsed))
    phase.elapsed >= 0 ||
        throw(ArgumentError("mixed Hall reservoir elapsed duration must be nonnegative"))
    for s = 1:ns
        first, next = phase.initial_next_index[s], phase.next_index[s]
        0 < first <= next <= max_next ||
            throw(ArgumentError("mixed Hall reservoir ID phase is out of range"))
        produced = BigInt(0)
        for i = (2s-1):2s
            cumulative = _mixed_pencil_reservoir_cumulative(config, i, phase.elapsed)
            n, carry = HybridPlasmaPIC._open_hall_split_carry(cumulative)
            carry == phase.alpha[i] || throw(
                ArgumentError("mixed Hall reservoir face carry differs from exact elapsed flux"),
            )
            produced += n
        end
        first + produced == next ||
            throw(ArgumentError("mixed Hall reservoir next ID differs from the exact birth count"))
    end
    return nothing
end

function _mixed_pencil_reservoir_plan(config, phase, h::T, global_old_count::Integer, op) where {T}
    plan, _ = _agree_configuration(op.comm, _MIXED_PENCIL_RESERVOIR) do
        _mixed_pencil_reservoir_validate_phase(config, phase)
        h isa eltype(op.L) && isfinite(h) && h > 0 || throw(
            ArgumentError("mixed Hall reservoir requires a positive represented duration"),
        )
        0 <= global_old_count <= config.max_particles ||
            throw(ArgumentError("mixed Hall reservoir old count exceeds max_particles"))
        duration = HybridPlasmaPIC._exact_rational(h)
        closing = phase.elapsed + duration
        profiles = get(config, :flux_profiles, nothing)
        windows =
            profiles === nothing ? nothing :
            map(profile -> _mixed_pencil_flux_window(profile, phase.elapsed, closing), profiles)
        exact_plan = if windows === nothing
            map(phase.alpha, config.rates) do carry, rate
                HybridPlasmaPIC._open_hall_split_carry(carry + rate * duration)
            end
        else
            map(phase.alpha, config.rates, windows) do carry, rate, window
                exposure = window === nothing ? duration : window.exposure
                HybridPlasmaPIC._open_hall_split_carry(carry + rate * exposure)
            end
        end
        total = sum(first, exact_plan)
        total <= config.max_births ||
            throw(ArgumentError("mixed Hall predicted births exceed max_births"))
        global_old_count + total <= config.max_particles || throw(
            ArgumentError(
                "mixed Hall old count plus all births exceeds max_particles before exits",
            ),
        )
        counts = map(row -> Int(first(row)), exact_plan)
        alpha = map(last, exact_plan)
        max_next = HybridPlasmaPIC._PARTICLE_ID_MAX_INDEX + UInt64(1)
        next = ntuple(length(phase.next_index)) do s
            candidate = BigInt(phase.next_index[s]) + counts[2s-1] + counts[2s]
            candidate <= max_next ||
                throw(ArgumentError("mixed Hall reservoir exhausted a species namespace"))
            return UInt64(candidate)
        end
        proposed = (
            alpha = alpha,
            next_index = next,
            initial_next_index = phase.initial_next_index,
            elapsed = closing,
        )
        _mixed_pencil_reservoir_validate_phase(config, proposed)
        reservation = (
            counts = counts,
            first_index = phase.next_index,
            phase = proposed,
            total = Int(total),
        )
        # Equal reservations can use different seeds, velocity laws or draw budgets.
        # Agree before sampling, including on the limit applied after the global draw sum.
        windows === nothing || (reservation = merge(reservation, (; windows)))
        return reservation, config
    end
    return plan
end

@inline function _mixed_pencil_birth_ordinals(offset::Int, count::Int, rank::Int, ranks::Int)
    first_owned = mod(rank - mod(offset, ranks), ranks) + 1
    return first_owned:ranks:count
end

function _mixed_pencil_reservoir_births(
    config,
    plan,
    retained::Vector{P},
    h::T,
    op::DistributedMixedShockOperators{D,T},
    walls,
) where {D,T,P<:HybridPlasmaPIC.ParticleSet{D,T}}
    comm = op.comm
    rank, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    random = HybridPlasmaPIC.Random
    stream = HybridPlasmaPIC._combine_seed(config.seed, _MIXED_PENCIL_RESERVOIR_STREAM)
    draws = HybridPlasmaPIC._ReservoirDrawView(random.Xoshiro(stream), config.max_draws, 0)
    empty = HybridPlasmaPIC._OpenHallExchange()
    born, exited = fill(empty, length(plan.counts)), fill(empty, length(plan.counts))
    ion_wall = _mixed_pencil_empty_ion_wall(walls, length(plan.counts))
    event = HybridPlasmaPIC._open_hall_event
    add = HybridPlasmaPIC._open_hall_exchange_add
    exact = HybridPlasmaPIC._exact_rational
    duration = exact(h)
    windows = get(plan, :windows, nothing)
    profiles = get(config, :flux_profiles, nothing)
    start = 0
    particles = P[]
    for (s, ps) in enumerate(retained)
        nleft, nright = plan.counts[2s-1], plan.counts[2s]
        ordinals = (
            _mixed_pencil_birth_ordinals(start, nleft, rank, ranks),
            _mixed_pencil_birth_ordinals(start + nleft, nright, rank, ranks),
        )
        start += nleft + nright
        reserved = sum(length, ordinals)
        if iszero(reserved)
            push!(particles, ps)
            continue
        end
        # Input rows already belong to a detached old-particle transaction.
        # For this row a single allocation leaves space for every local birth.
        n = length(ps.weight)
        batch = HybridPlasmaPIC.ParticleSet{D,T}(Base.checked_add(n, reserved); q = ps.q, m = ps.m)
        stored = (batch.x..., batch.v..., batch.weight, batch.id, batch.tag)
        for (target, original) in zip(stored, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
            isempty(original) || copyto!(target, 1, original, 1, n)
        end
        for face = 1:2
            slot = 2(s - 1) + face
            source = config.sources[s][face]
            window = windows === nothing ? nothing : windows[slot]
            profile = window === nothing ? nothing : (profiles::Tuple)[slot]
            first_index = plan.first_index[s] + UInt64(face == 1 ? 0 : nleft)
            for i in ordinals[face]
                index = first_index + UInt64(i - 1)
                id = HybridPlasmaPIC.global_particle_id(index; species = config.namespaces[s])
                random.seed!(draws.rng, HybridPlasmaPIC._combine_seed(stream, id))
                sampled = HybridPlasmaPIC._open_hall_sample_birth(draws, source, face, op.L)
                velocity = sampled.velocity
                receipt = event(ps, source.weight, velocity)
                born[slot] = add(born[slot], receipt)
                age = if window === nothing
                    duration * exact(sampled.age_draw)
                else
                    _mixed_pencil_flux_birth_age(profile, window, sampled.age_draw, duration)
                end
                path = _mixed_pencil_apply_ion_boundary!(
                    ion_wall,
                    s,
                    ps,
                    sampled.position,
                    velocity,
                    source.weight,
                    age,
                    op.L,
                    walls,
                )
                if path.face == 0
                    n += 1
                    HybridPlasmaPIC._open_hall_put_particle!(
                        batch,
                        n,
                        path.position,
                        path.velocity,
                        path.weight,
                        id,
                        source.tag,
                    )
                else
                    out = 2(s - 1) + path.face
                    escape =
                        path.velocity === velocity && path.weight === source.weight ? receipt :
                        event(ps, path.weight, path.velocity)
                    exited[out] = add(exited[out], escape)
                end
            end
        end
        # A loop, not a closure: capturing the counter `n` would box it for every birth.
        for array in stored
            resize!(array, n)
        end
        push!(particles, batch)
    end
    start == plan.total ||
        throw(ArgumentError("mixed Hall reservoir birth plan population count differs"))
    return particles,
    (born = born, exited = exited, draws = BigInt(draws.used), ion_wall = ion_wall)
end

function _mixed_pencil_reservoir_inject(config, plan, retained, h, op, walls)
    context, comm = _MIXED_PENCIL_RESERVOIR, op.comm
    empty = HybridPlasmaPIC._OpenHallExchange()
    zeros_event() = fill(empty, length(plan.counts))
    initial = (
        born = zeros_event(),
        exited = zeros_event(),
        draws = BigInt(0),
        ion_wall = _mixed_pencil_empty_ion_wall(walls, length(plan.counts)),
    )
    iszero(plan.total) && return merge((particles = retained,), initial)
    particles, local_receipt =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "detached birth trajectories") do
            _mixed_pencil_reservoir_births(config, plan, retained, h, op, walls)
        end
    add_event = HybridPlasmaPIC._open_hall_exchange_add
    add(a, b) = (
        born = map(add_event, a.born, b.born),
        exited = map(add_event, a.exited, b.exited),
        draws = a.draws + b.draws,
        ion_wall = _mixed_pencil_ion_wall_add(a.ion_wall, b.ion_wall),
    )
    receipt = _pencil_exact_sum(comm, context, "local events", "global events", initial, add) do
        local_receipt
    end
    receipt.draws <= config.max_draws ||
        throw(HybridPlasmaPIC.ReservoirDrawBudgetError(config.max_draws))
    all(row -> row[1].count == row[2], zip(receipt.born, plan.counts)) || throw(
        ArgumentError("mixed Hall reservoir birth receipts differ from the exact reservation"),
    )
    validate = HybridPlasmaPIC._open_hall_exchange_valid
    foreach(validate, receipt.born)
    foreach(validate, receipt.exited)
    scalars = _mixed_pencil_wall_needs_factors(walls) ? map(ps -> (ps.q, ps.m), particles) : nothing
    _mixed_pencil_validate_ion_wall(
        walls,
        receipt.ion_wall,
        receipt.exited,
        op.L[1],
        plan.total,
        scalars,
    )
    for s in eachindex(config.namespaces)
        born = add_event(receipt.born[2s-1], receipt.born[2s])
        exited = add_event(receipt.exited[2s-1], receipt.exited[2s])
        loss = _mixed_pencil_wall_loss(exited, receipt.ion_wall, (2s - 1, 2s))
        inventory = add_event(born, loss, -1)
        momentum = inventory.momentum
        normal_wall_impulse = _mixed_pencil_normal_wall_impulse(receipt.ion_wall, s)
        momentum = Base.setindex(momentum, momentum[1] - normal_wall_impulse, 1)
        validate(
            HybridPlasmaPIC._OpenHallExchange(
                inventory.count,
                inventory.mass,
                inventory.charge,
                momentum,
                inventory.kinetic,
            ),
        )
    end
    return merge((particles = particles,), receipt)
end
