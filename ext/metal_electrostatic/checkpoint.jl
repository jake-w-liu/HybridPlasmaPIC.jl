import Serialization

const _MES_PAYLOAD_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :time,
    :step,
    :last_dt,
    :species,
    :fields,
    :previous,
    :previous_vx,
    :last_impulse,
    :runtime,
)
const _MES_PARTICLE_KEYS = (:x, :v, :weight, :id, :tag, :q, :m)

_mes_schema(::_MES.CIC) = 1
_mes_schema(::_MES.TSC) = 2
function _mes_schema(st::_ResidentMetalES)
    base = _mes_schema(st.shape)
    _mes_photo_config(st.configuration) === nothing || return base + 22
    _mes_pair_config(st.configuration) === nothing || return base + 20
    coulomb = _mes_coulomb_config(st.configuration)
    if coulomb !== nothing
        cross = _mes_coulomb_cross(coulomb)
        cross_offset = cross === nothing ? 4 : 6
        weight_offset = _mes_coulomb_stochastic(coulomb) ? 4 : 0
        return base + cross_offset + weight_offset + (_des_cross_reuse(cross) ? 8 : 0)
    end
    _mes_bath_config(st.configuration) === nothing || return base + 2
    return base
end

function _mes_host_keys(s, expected)
    s isa NamedTuple && keys(s) == expected ||
        throw(ArgumentError("Metal electrostatic checkpoint record inventory differs"))
    return nothing
end

function _mes_host_vector(a, ::Type{T}, n) where {T}
    a isa Vector{T} && length(a) == n || throw(
        ArgumentError("Metal electrostatic checkpoint requires ordinary matching CPU vectors"),
    )
    return nothing
end

function _mes_host_physical(arrays, n; owner = "Metal electrostatic checkpoint")
    for a in arrays
        _mes_host_vector(a, Float32, n)
        all(_mes_supported, a) || throw(ArgumentError("$owner physical data exceed native range"))
    end
    return nothing
end

function _mes_pair_host_inventory(st, saved, policy, phase, lifetimes = nothing)
    counts = map(ps -> length(ps.weight), saved.species)
    dt = st.configuration.dt
    if lifetimes === nothing
        _mes_pair_phase(policy, phase, saved.time, saved.step, dt, counts)
    else
        _mes_photo_phase(policy, phase, saved.time, saved.step, dt, counts)
    end
    ids = Set{UInt64}()
    for (s, ps) in enumerate(saved.species)
        before = phase.initial_counts[s]
        for i = 1:before
            id = ps.id[i]
            0 < id <= phase.initial_max_id && !(id in ids) ||
                throw(ArgumentError("Metal electrostatic checkpoint original pair IDs are invalid"))
            push!(ids, id)
        end
        for rank = 1:phase.born
            i = before + rank
            slot = lifetimes === nothing ? rank : _mes_photo_slot(lifetimes[rank])
            ps.id[i] == _mes_pair_id(phase.initial_max_id, slot, s) &&
                isequal(ps.weight[i], policy.weight) &&
                ps.tag[i] == policy.tag || throw(
                ArgumentError("Metal electrostatic checkpoint pair ID, weight or tag differs"),
            )
        end
    end
    maximum(ids; init = zero(UInt64)) == phase.initial_max_id || throw(
        ArgumentError(
            "Metal electrostatic checkpoint pair namespace has the wrong high-water mark",
        ),
    )
    return nothing
end

function _mes_photo_host_count(lifetimes, exposure)
    lo, hi = 1, length(lifetimes) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        depth = _MES._exact_rational(_mes_photo_depth(lifetimes[mid]))
        if depth <= exposure
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo - 1
end

function _mes_photo_host_source(s, st, policy)
    stock = s.photo_source
    _mes_host_keys(stock, (:phase, :lifetimes))
    lifetimes = stock.lifetimes
    _mes_host_vector(lifetimes, UInt64, policy.capacity)
    seen = falses(policy.capacity)
    previous = zero(UInt64)
    for record in lifetimes
        slot = Int(_mes_photo_slot(record))
        depth = _mes_photo_depth(record)
        record > previous &&
            1 <= slot <= policy.capacity &&
            !seen[slot] &&
            _mes_supported(depth) &&
            depth > 0.0f0 || throw(
            ArgumentError("Metal photoionization checkpoint optical table is outside its domain"),
        )
        seen[slot] = true
        previous = record
    end
    _mes_pair_host_inventory(st, s, policy, stock.phase, lifetimes)
    Q = _MES._exact_rational
    opens = Q(policy.hazard) * Q(stock.phase.last_opening)
    closes = Q(policy.hazard) * Q(s.time)
    before = _mes_photo_host_count(lifetimes, opens)
    after = _mes_photo_host_count(lifetimes, closes)
    after == stock.phase.born && after - before == stock.phase.last_born || throw(
        ArgumentError("Metal photoionization checkpoint optical prefix differs from its clock"),
    )
    return lifetimes
end

function _mes_host_state(s, st)
    pair_config = _mes_pair_config(st.configuration)
    photo_config = _mes_photo_config(st.configuration)
    bath_config = _mes_bath_config(st.configuration)
    coulomb_config = _mes_coulomb_config(st.configuration)
    stochastic = coulomb_config !== nothing && _mes_coulomb_stochastic(coulomb_config)
    payload = if coulomb_config !== nothing
        (_MES_PAYLOAD_KEYS..., :coulomb_source)
    elseif bath_config !== nothing
        (_MES_PAYLOAD_KEYS..., :velocity_bath)
    elseif photo_config !== nothing
        (_MES_PAYLOAD_KEYS..., :photo_source)
    elseif pair_config !== nothing
        (_MES_PAYLOAD_KEYS..., :pair_supply)
    else
        _MES_PAYLOAD_KEYS
    end
    _mes_host_keys(s, payload)
    s.integrator === :metal_electrostatic_d1 &&
        s.schema === _mes_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported Metal electrostatic checkpoint family, schema or phase"))
    cfg = st.configuration
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("Metal electrostatic checkpoint fixed configuration differs"))
    _mes_phase(s.initialized, s.time, s.step, s.last_dt, cfg.dt)
    isequal(s.time, _MES._fixed_step_replayed_time(cfg.dt, s.step)) || throw(
        ArgumentError("Metal electrostatic checkpoint time differs from its fixed step history"),
    )
    _mes_host_keys(s.runtime, (:julia, :metal, :device))
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("Metal electrostatic checkpoint requires runtime provenance strings"))
    s.species isa Vector &&
        s.previous_vx isa Vector &&
        length(s.species) == length(s.previous_vx) == length(st.species) ||
        throw(ArgumentError("Metal electrostatic checkpoint population order differs"))
    source = get(s, :coulomb_source, get(s, :velocity_bath, nothing))
    if bath_config !== nothing || coulomb_config !== nothing
        _mes_host_keys(source, (:phase, :populations))
        if coulomb_config === nothing
            _mes_validate_bath_phase(bath_config, source.phase, s.step)
        else
            _mes_validate_coulomb_phase(coulomb_config, source.phase, s.step)
        end
        source.populations isa Vector && length(source.populations) == length(s.species) ||
            throw(ArgumentError("Metal electrostatic checkpoint source population order differs"))
    end

    _mes_host_keys(s.fields, (:rho, :Ex))
    _mes_host_keys(s.previous, (:rho, :Ex))
    fields = (s.fields.rho, s.fields.Ex, s.previous.rho, s.previous.Ex, s.last_impulse)
    _mes_host_physical(fields, only(cfg.n))
    arrays = AbstractArray[fields...]
    bath_has_weight = false
    for (i, ps) in enumerate(s.species)
        _mes_host_keys(ps, _MES_PARTICLE_KEYS)
        ps.q isa Float32 && ps.m isa Float32 && isequal((ps.q, ps.m), cfg.species[i]) ||
            throw(ArgumentError("Metal electrostatic checkpoint original particle factors differ"))
        ps.x isa Tuple{Vector{Float32}} &&
            ps.v isa NTuple{3,Vector{Float32}} &&
            ps.weight isa Vector{Float32} || throw(
            ArgumentError("Metal electrostatic checkpoint requires ordinary CPU particle storage"),
        )
        n = length(ps.weight)
        0 <= n <= _MES_PARTICLE_LIMIT || throw(
            ArgumentError("Metal electrostatic checkpoint particle count exceeds its index range"),
        )
        old = s.previous_vx[i]
        physical = (ps.x..., ps.v..., ps.weight, old)
        _mes_host_physical(physical, n)
        _mes_host_vector(ps.id, UInt64, n)
        _mes_host_vector(ps.tag, UInt32, n)
        all(x -> 0 <= x < only(cfg.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("Metal electrostatic checkpoint positions or weights are invalid"))
        if iszero(s.step)
            isequal(ps.v[1], old) || throw(
                ArgumentError("unstepped Metal electrostatic history differs from loaded velocity"),
            )
        end
        append!(arrays, (physical..., ps.id, ps.tag))
        if source !== nothing
            pop = source.populations[i]
            active =
                coulomb_config === nothing ? _mes_bath_active(bath_config, i) :
                _mes_coulomb_active(coulomb_config, i)
            (pop !== nothing) == active || throw(
                ArgumentError("Metal electrostatic checkpoint active source population differs"),
            )
            if pop !== nothing
                if coulomb_config !== nothing
                    if !isempty(ps.weight)
                        reference = first(ps.weight)
                        valid_weights =
                            stochastic ? all(>(0.0f0), ps.weight) :
                            reference > 0.0f0 && all(==(reference), ps.weight)
                        valid_weights || throw(
                            ArgumentError("Metal electrostatic Coulomb checkpoint weights differ"),
                        )
                    end
                elseif !_mes_bath_identity(bath_config.coefficients[i])
                    bath_has_weight |= any(>(0), ps.weight)
                end
                _mes_host_keys(pop, (:pre_vx, :previous_transverse))
                pop.previous_transverse isa NTuple{2,Vector{Float32}} || throw(
                    ArgumentError("Metal electrostatic checkpoint source velocity layout differs"),
                )
                extra = (pop.pre_vx, pop.previous_transverse...)
                _mes_host_physical(extra, n)
                if iszero(s.step)
                    isequal(extra, ps.v) || throw(
                        ArgumentError("unstepped Metal source velocities differ from loaded state"),
                    )
                end
                append!(arrays, extra)
            end
        end
    end
    if bath_config !== nothing && !bath_has_weight
        isequal(source.phase, _mes_zero_bath(source.phase.epoch)) ||
            throw(ArgumentError("Metal electrostatic bath without active weight has a transfer"))
    end
    if coulomb_config !== nothing
        phase = source.phase
        counts = (
            length(ps.weight) for
            (i, ps) in enumerate(s.species) if _mes_coulomb_self_active(coulomb_config, i)
        )
        _des_self_events_fit(phase, counts, only(cfg.n), s.step) || throw(
            ArgumentError(
                "Metal electrostatic Coulomb checkpoint event count exceeds its population bound",
            ),
        )
        cross = _mes_coulomb_cross(coulomb_config)
        if cross !== nothing
            a, b = map(i -> s.species[i].weight, cross.species)
            cap = _des_cross_cap(cross, length(a), length(b))
            (stochastic || iszero(cap) || first(a) == first(b)) || throw(
                ArgumentError("Metal electrostatic checkpoint lacks a common cross Coulomb weight"),
            )
            _des_cross_events_fit(phase.cross, cap, s.step) || throw(
                ArgumentError(
                    "Metal electrostatic cross Coulomb checkpoint count exceeds its population bound",
                ),
            )
        end
    end
    if iszero(s.step)
        isequal(s.fields, s.previous) && all(iszero, s.last_impulse) || throw(
            ArgumentError(
                "unstepped Metal electrostatic history must have identical fields and zero impulse",
            ),
        )
    end
    if photo_config !== nothing
        push!(arrays, _mes_photo_host_source(s, st, photo_config))
    elseif pair_config !== nothing
        _mes_pair_host_inventory(st, s, pair_config, s.pair_supply)
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _MES._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("Metal electrostatic checkpoint arrays must be independent"))
    end
    return nothing
end

_MES._validate_checkpoint_state(s, st::_ResidentMetalES) = _mes_host_state(s, st)

_mes_snapshot_fields(f) = (rho = Array(f.rho), Ex = Array(f.Ex))
_mes_snapshot_particle(ps) = (
    x = map(Array, ps.x),
    v = map(Array, ps.v),
    weight = Array(ps.weight),
    id = Array(ps.id),
    tag = Array(ps.tag),
    q = ps.q,
    m = ps.m,
)

function _mes_snapshot_source(source)
    populations = map(source.populations) do pop
        pop === nothing && return nothing
        return (
            pre_vx = Array(pop.pre_vx),
            previous_transverse = map(Array, pop.previous_transverse),
        )
    end
    return (phase = source.phase, populations = populations)
end

function _mes_snapshot_locked(st, species)
    Metal.device() == st.device || throw(ArgumentError("Metal electrostatic task device differs"))
    return _mes_batch() do
        _mes_boundary!(st, species)
        _mes_ready!(st, "snapshot boundary")
        version = Base.pkgversion(Metal)
        version isa VersionNumber ||
            throw(ArgumentError("Metal electrostatic runtime provenance is unavailable"))
        s = (
            integrator = :metal_electrostatic_d1,
            schema = _mes_schema(st),
            configuration = st.configuration,
            phase = :synchronized_integer,
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            species = [_mes_snapshot_particle(ps) for ps in species],
            fields = _mes_snapshot_fields(st.fields),
            previous = _mes_snapshot_fields(st.previous),
            previous_vx = map(Array, st.previous_vx),
            last_impulse = Array(st.last_impulse),
            runtime = (
                julia = string(VERSION),
                metal = string(version),
                device = string(st.device),
            ),
        )
        st.bath === nothing || (s = merge(s, (; velocity_bath = _mes_snapshot_source(st.bath))))
        st.coulomb === nothing ||
            (s = merge(s, (; coulomb_source = _mes_snapshot_source(st.coulomb))))
        if st.photo_stock !== nothing
            phase = st.pair_supply
            policy = _mes_photo_config(st.configuration)
            old, born = _mes_photo_counts(st, st.photo_stock, policy, phase.last_opening, st.time)
            born == phase.born && born - old == phase.last_born || throw(
                ArgumentError(
                    "Metal electrostatic live photoionization clock differs from its optical table",
                ),
            )
            photo = (phase = phase, lifetimes = Array(st.photo_stock.lifetimes))
            s = merge(s, (photo_source = photo,))
        elseif st.pair_supply !== nothing
            s = merge(s, (pair_supply = st.pair_supply,))
        end
        _mes_host_state(s, st)
        s
    end
end

"""
    metal_electrostatic_host_snapshot(st, species=st.species)

Explicitly transfer the synchronized Metal phase and accepted prior fields,
longitudinal velocities and current impulse to detached CPU arrays.
An active velocity source also carries the transverse and longitudinal
velocities immediately before the source.
"""
function _MES.metal_electrostatic_host_snapshot(
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    _mes_acquire(st)
    try
        return _mes_snapshot_locked(st, species)
    finally
        _mes_release(st)
    end
end

"""
    metal_electrostatic_host_diagnostics(st, species=st.species)

Report exact stored energy, charge continuity, zero-mean electrostatic
Ampère consistency, and separate physical and gauge-projected source work
from one explicit host snapshot.
"""
function _MES.metal_electrostatic_host_diagnostics(
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    s = _MES.metal_electrostatic_host_snapshot(st, species)
    Q = _MES._exact_rational
    f, old, I = s.fields, s.previous, s.last_impulse
    n, dx = only(s.configuration.n), Q(only(s.configuration.dx))
    rho_mean = _MES._exact_float_sum(f.rho) / n
    previous_rho_mean = _MES._exact_float_sum(old.rho) / n
    impulse_mean = _MES._exact_float_sum(I) / n
    gauss = continuity = ampere = raw_work = projected_work = zero(Rational{BigInt})
    for i in eachindex(I)
        j = _mes_previous(i, n)
        new_E, old_E = Q(f.Ex[i]), Q(old.Ex[i])
        impulse, rho = Q(I[i]), Q(f.rho[i])
        gauss = max(gauss, abs((new_E - Q(f.Ex[j])) / dx - rho + rho_mean))
        continuity = max(continuity, abs(rho - Q(old.rho[i]) + (impulse - Q(I[j])) / dx))
        ampere = max(ampere, abs(new_E - old_E + impulse - impulse_mean))
        average = (old_E + new_E) / 2
        raw_work += impulse * average
        projected_work += (impulse - impulse_mean) * average
    end
    raw_work *= dx
    projected_work *= dx
    electric = dx * _MES._field_square_sum_exact((f.Ex,)) / 2
    delta_electric = electric - dx * _MES._field_square_sum_exact((old.Ex,)) / 2
    populations = _MES.ParticleSet{1,Float32}[
        _MES.ParticleSet{1,Float32}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    kinetic = _MES._kinetic_energy_rational(populations)
    delta_kinetic = source_work = zero(Rational{BigInt})
    source_momentum = (source_work, source_work, source_work)
    bath = get(s, :velocity_bath, nothing)
    coulomb = get(s, :coulomb_source, nothing)
    source = bath === nothing ? coulomb : bath
    for (index, (ps, previous)) in enumerate(zip(s.species, s.previous_vx))
        saved = source === nothing ? nothing : source.populations[index]
        if saved === nothing
            increment = sum(eachindex(previous); init = zero(Rational{BigInt})) do i
                Q(ps.weight[i]) * (Q(ps.v[1][i])^2 - Q(previous[i])^2)
            end
            delta_kinetic += Q(ps.m) * increment / 2
        else
            opening = (previous, saved.previous_transverse...)
            staged = (saved.pre_vx, saved.previous_transverse...)
            mass = Q(ps.m)
            for i in eachindex(previous)
                weighted_mass = mass * Q(ps.weight[i])
                for d = 1:3
                    after = Q(ps.v[d][i])
                    before = Q(staged[d][i])
                    delta_kinetic += weighted_mass * (after^2 - Q(opening[d][i])^2) / 2
                    source_work += weighted_mass * (after^2 - before^2) / 2
                    p = source_momentum[d] + weighted_mass * (after - before)
                    source_momentum = Base.setindex(source_momentum, p, d)
                end
            end
        end
    end
    result = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        electric_energy = electric,
        total_energy = kinetic + electric,
        raw_grid_charge = dx * n * rho_mean,
        projected_mean_charge = rho_mean,
        electric_mean = _MES._exact_float_sum(f.Ex) / n,
        last_raw_charge_change = dx * n * (rho_mean - previous_rho_mean),
        last_projected_mean_impulse = impulse_mean,
        projected_gauss_error = gauss,
        last_charge_continuity_error = continuity,
        last_projected_ampere_error = ampere,
        last_raw_source_work = raw_work,
        last_projected_source_work = projected_work,
        last_electric_change = delta_electric,
        last_kinetic_change = delta_kinetic,
        last_field_work_residual = delta_electric + projected_work,
        last_particle_work_residual = delta_kinetic - raw_work,
        last_total_energy_change = delta_electric + delta_kinetic,
    )
    if haskey(s, :photo_source)
        source, policy = s.photo_source, s.configuration.photoionization
        phase = source.phase
        rows = (phase.born-phase.last_born+1):phase.born
        last_transfer = _mes_photo_transfer(policy, s.species, source.lifetimes, rows)
        total_transfer = _mes_photo_transfer(policy, s.species, source.lifetimes, 1:phase.born)
        kinetic_birth = last_transfer.kinetic_energy
        return merge(
            result,
            (
                last_kinetic_change = delta_kinetic + kinetic_birth,
                last_total_energy_change = delta_electric + delta_kinetic + kinetic_birth,
                photoionization = merge(
                    phase,
                    (; remaining = policy.capacity - phase.born, last_transfer, total_transfer),
                ),
            ),
        )
    end
    if haskey(s, :pair_supply)
        phase, policy = s.pair_supply, s.configuration.pair_supply
        last_transfer = _mes_pair_transfer(policy, s.species, phase.last_born)
        total_transfer = _mes_pair_transfer(policy, s.species, phase.born)
        return merge(
            result,
            (
                last_kinetic_change = delta_kinetic + last_transfer.kinetic_energy,
                last_total_energy_change = delta_electric +
                                           delta_kinetic +
                                           last_transfer.kinetic_energy,
                pair_supply = merge(
                    phase,
                    (; remaining = policy.capacity - phase.born, last_transfer, total_transfer),
                ),
            ),
        )
    end
    source === nothing && return result
    transfer = (last_exact_work = source_work, last_exact_momentum = source_momentum)
    result = merge(result, (; last_particle_work_residual = delta_kinetic - raw_work - source_work))
    if bath !== nothing
        return merge(result, (; velocity_bath = merge(bath.phase, transfer)))
    end
    receipts = merge(coulomb.phase, transfer)
    if haskey(coulomb.phase, :cross)
        policy = s.configuration.coulomb.cross
        cross = merge((species = policy.species,), coulomb.phase.cross)
        _des_cross_reuse(policy) && (cross = merge(cross, (pairing = :reuse,)))
        receipts = merge(receipts, (; cross))
    end
    return merge(result, (; coulomb_source = receipts))
end

_mes_upload(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
_mes_upload_fields(f) = _MetalESFields(_mes_upload(f.rho), _mes_upload(f.Ex))

function _mes_upload_bath(st, counts, saved)
    saved === nothing && return nothing
    bath = _mes_new_bath(_mes_bath_config(st.configuration), counts, saved.phase)
    for (pop, history) in zip(bath.populations, saved.populations)
        pop === nothing && continue
        copyto!(pop.pre_vx, history.pre_vx)
        foreach(copyto!, pop.previous_transverse, history.previous_transverse)
    end
    return bath
end

function _mes_replay_bath!(st, bath, particles, step)
    (bath === nothing || iszero(step)) && return nothing
    counter_step = _MES._counter_cell_word("Metal electrostatic bath step", step, 1)
    pre_vx =
        [pop === nothing ? ps.v[1] : pop.pre_vx for (pop, ps) in zip(bath.populations, particles)]
    work, momentum = _mes_bath_kernels!(st, bath, particles, counter_step, pre_vx, true)
    isequal(work, bath.phase.last_work) && isequal(momentum, bath.phase.last_momentum) ||
        throw(ArgumentError("Metal electrostatic bath checkpoint transfer differs on replay"))
    return nothing
end

function _mes_upload_coulomb(st, counts, saved)
    saved === nothing && return nothing
    source = _mes_new_coulomb(
        _mes_coulomb_config(st.configuration),
        counts,
        only(st.configuration.n),
        saved.phase,
    )
    for (pop, history) in zip(source.populations, saved.populations)
        pop === nothing && continue
        copyto!(pop.pre_vx, history.pre_vx)
        foreach(copyto!, pop.previous_transverse, history.previous_transverse)
    end
    return source
end

function _mes_replay_coulomb!(st, source, particles, step)
    (source === nothing || iszero(step)) && return nothing
    counter_step = _MES._counter_cell_word("Metal electrostatic Coulomb step", step, 1)
    positions = [only(ps.x) for ps in particles]
    opening = [
        pop === nothing ? ps.v : (pop.pre_vx, pop.previous_transverse...) for
        (pop, ps) in zip(source.populations, particles)
    ]
    work, momentum, pair_events, triplets, changes =
        _mes_coulomb_kernels!(st, source, particles, counter_step, positions, opening, true)
    phase = source.phase
    isequal(
        (work, momentum, pair_events, triplets),
        (phase.transfer.last_work, phase.transfer.last_momentum, phase.pair_events, phase.triplets),
    ) || throw(
        ArgumentError(
            "Metal electrostatic Coulomb checkpoint transfer or pairing differs on replay",
        ),
    )
    if changes !== nothing
        cross = phase.cross
        expected = map(k -> (k.last_work, k.last_momentum), cross.transfer)
        isequal(expected, changes.transfer) && cross.pair_events == changes.pairs || throw(
            ArgumentError(
                "Metal electrostatic cross Coulomb checkpoint transfer or pairing differs on replay",
            ),
        )
    end
    return nothing
end

function _mes_restore!(st, species, saved)
    _mes_storage(st, species; bound = false)
    # Both entry points decode a private payload. Check its original alias
    # graph before uploading to independent device arrays.
    _mes_host_state(saved, st)
    prepared = _mes_batch() do
        particles = _MESParticle[
            _MES.ParticleSet{1,Float32}(
                map(_mes_upload, r.x),
                map(_mes_upload, r.v),
                _mes_upload(r.weight),
                _mes_upload(r.id),
                _mes_upload(r.tag),
                r.q,
                r.m,
            ) for r in saved.species
        ]
        counts = Int[length(ps.weight) for ps in particles]
        motion = map(_mes_motion, counts)
        previous_vx = map(_mes_upload, saved.previous_vx)
        bath = _mes_upload_bath(st, counts, get(saved, :velocity_bath, nothing))
        coulomb = _mes_upload_coulomb(st, counts, get(saved, :coulomb_source, nothing))
        photo = get(saved, :photo_source, nothing)
        pair_supply = photo === nothing ? get(saved, :pair_supply, nothing) : photo.phase
        pair_prefix =
            pair_supply === nothing ? nothing :
            _mes_pair_prefix(particles, pair_supply.initial_counts)
        fields, previous = _mes_upload_fields(saved.fields), _mes_upload_fields(saved.previous)
        last_impulse = _mes_upload(saved.last_impulse)
        arrays = Any[
            _mes_owned(st)...,
            _mes_arrays(fields)...,
            _mes_arrays(previous)...,
            last_impulse,
        ]
        for (ps, vx, w) in zip(particles, previous_vx, motion)
            append!(arrays, _mes_binding(ps))
            push!(arrays, vx)
            append!(arrays, _mes_arrays(w))
        end
        _mes_bath_arrays!(arrays, bath)
        if pair_prefix !== nothing
            for leaves in pair_prefix
                append!(arrays, leaves)
            end
        end
        _mes_independent(_mes_coulomb_arrays!(arrays, coulomb))
        fill!(st.flag, UInt32(0))
        photo_stock = if photo === nothing
            nothing
        else
            stock = _mes_restore_photo_stock(st, saved, photo)
            push!(arrays, stock.lifetimes, stock.counts)
            _mes_independent(arrays)
            stock
        end
        _mes_validate_particles(st, particles)
        _mes_coulomb_admit_weights!(st, coulomb, particles)
        n = only(st.configuration.n)
        _mes_launch!(
            st,
            _mes_validate_fields!,
            n,
            (_mes_arrays(fields)..., _mes_arrays(previous)..., last_impulse),
        )
        for vx in previous_vx
            _mes_launch!(st, _mes_validate_fields!, length(vx), (vx,))
        end
        # Stored charge already owns the original atomic summation. Reuse the
        # device Gauss owner on that charge without redepositing particles.
        for phase in (fields, previous)
            replay = st.candidate.Ex
            _mes_field_from_charge!(st, replay, phase.rho)
            _mes_launch!(st, _mes_check_field_phase!, n, phase.Ex, replay)
        end
        binding = [_mes_binding(ps) for ps in particles]
        if pair_supply !== nothing
            opening = Tuple(count - pair_supply.last_born for count in counts)
            _mes_apply_growth!(
                st,
                binding,
                previous_vx,
                pair_supply,
                opening,
                photo_stock,
                Val(true),
            )
        end
        _mes_ready!(st, "restored state")
        _mes_replay_bath!(st, bath, particles, saved.step)
        _mes_replay_coulomb!(st, coulomb, particles, saved.step)
        (;
            fields,
            previous,
            candidate = st.fields,
            previous_vx,
            motion,
            bath,
            coulomb,
            pair_supply,
            pair_prefix,
            photo_stock,
            last_impulse,
            counts,
            binding,
            time = saved.time,
            step = saved.step,
            last_dt = saved.last_dt,
        )
    end
    return _mes_commit!(st, prepared)
end

function _MES.save_checkpoint(
    path::AbstractString,
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    _mes_acquire(st)
    try
        return _MES._save_checkpoint(path, st, _mes_snapshot_locked(st, species))
    finally
        _mes_release(st)
    end
end

_MES.load_checkpoint!(st::_ResidentMetalES, path::AbstractString) =
    _MES.load_checkpoint!(st, st.species, path)

function _MES.load_checkpoint!(st::_ResidentMetalES, species::AbstractVector, path::AbstractString)
    _mes_acquire(st)
    try
        return _mes_restore!(st, species, Serialization.deserialize(path))
    finally
        _mes_release(st)
    end
end

function _MES.archive_run(
    path::AbstractString,
    st::_ResidentMetalES,
    species::AbstractVector = st.species;
    kwargs...,
)
    _mes_acquire(st)
    try
        return _MES._archive_run(path, st, _mes_snapshot_locked(st, species); kwargs...)
    finally
        _mes_release(st)
    end
end

_MES.load_archive!(st::_ResidentMetalES, path::AbstractString) =
    _MES.load_archive!(st, st.species, path)

function _MES.load_archive!(st::_ResidentMetalES, species::AbstractVector, path::AbstractString)
    _mes_acquire(st)
    try
        return _mes_restore!(st, species, _MES.load_run(path).state)
    finally
        _mes_release(st)
    end
end
