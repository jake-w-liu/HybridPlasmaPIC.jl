const _CES_PAYLOAD_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :poisson_multiplier,
    :phase,
    :initialized,
    :time,
    :step,
    :last_dt,
    :species,
    :fields,
    :runtime,
)

_ces_schema(::_CH.CIC) = 1
_ces_schema(::_CH.TSC) = 2
function _ces_schema(st::_ResidentCUDAElectrostatic)
    base = _ces_schema(st.shape)
    _ces_photo_config(st.configuration) === nothing || return base + 22
    _ces_pair_supply(st.configuration) === nothing || return base + 20
    cfg = _ces_coulomb(st.configuration)
    if cfg !== nothing
        cross = _ces_cross_channel(cfg)
        offset = cross === nothing ? 4 : 6
        weight_offset = _ces_stochastic_weights(cfg) ? 4 : 0
        haskey(cfg, :epsilon0) && return base + offset + weight_offset + 20
        return base + offset + weight_offset + (_des_cross_reuse(cross) ? 8 : 0)
    end
    return base + (_ces_bath(st.configuration) === nothing ? 0 : 2)
end

function _ces_check_multiplier(st)
    dx, expected = _ces_metadata(st.g.n, st.g.L)
    isequal(dx, st.g.dx) &&
        isequal(Array(st.g.ik), expected) &&
        st.g.gain == maximum(abs ∘ imag, expected) ||
        throw(ArgumentError("CUDA electrostatic configured and resident Poisson modes disagree"))
    return expected
end

include("../device_es_source_history.jl")

function _ces_pair_host_inventory(st, saved, policy, phase, lifetimes = nothing)
    counts = map(ps -> length(ps.weight), saved.species)
    if lifetimes === nothing
        _ces_pair_phase(policy, phase, saved.time, saved.step, st.dt, counts)
        _des_check_pair_history(policy, phase, st.dt, saved.step)
    else
        _ces_photo_phase(policy, phase, saved.time, saved.step, st.dt, counts)
        _des_check_photo_history(policy, phase, lifetimes, first, st.dt, saved.step)
    end
    original_ids = Set{UInt64}()
    for (s, ps) in enumerate(saved.species)
        before = phase.initial_counts[s]
        for i = 1:before
            id = ps.id[i]
            0 < id <= phase.initial_max_id && !(id in original_ids) ||
                throw(ArgumentError("CUDA electrostatic incoming original pair IDs are invalid"))
            push!(original_ids, id)
        end
        for p = 1:phase.born
            i = before + p
            slot = lifetimes === nothing ? p : lifetimes[p][2]
            ps.id[i] == _ces_pair_id(phase.initial_max_id, slot, s) &&
                isequal(ps.weight[i], policy.weight) &&
                ps.tag[i] == policy.tag ||
                throw(ArgumentError("CUDA electrostatic incoming pair metadata differ"))
        end
    end
    maximum(original_ids; init = zero(UInt64)) == phase.initial_max_id ||
        throw(ArgumentError("CUDA electrostatic incoming pair namespace starts at the wrong ID"))
    return nothing
end

# Check the stored charge against original represented stencil factors while
# allowing the device's atomic addition order. Each contribution incurs one
# scatter product, at most width*count positive additions, a division and a
# charge product, and at most two signed additions.
function _ces_pair_charge_replay(st, saved, phase)
    Q = _CH._exact_rational
    n, L, dx = only(st.g.n), only(st.g.L), only(st.g.dx)
    background = Q(st.background)
    expected = fill(background, n)
    magnitude = fill(abs(background), n)
    largest = maximum(ps -> length(ps.weight), saved.species)
    operations = _CH.width(st.shape) * largest + 5
    relative = Q(eps(Float64)) / 2
    limit = operations * relative / (1 - operations * relative)
    for (s, ps) in enumerate(saved.species)
        scale = Q(ps.q) / Q(dx)
        opening = phase.initial_counts[s]
        other = saved.species[3-s].x[1]
        other_opening = phase.initial_counts[3-s]
        for i in eachindex(ps.weight)
            x = ps.x[1][i]
            if i > opening && x == other[other_opening+i-opening]
                continue
            end
            f = _CH._periodic_cell_position(x, L, dx)
            st.shape isa _CH.CIC &&
                iszero(f) &&
                !iszero(x) &&
                throw(ArgumentError("CUDA electrostatic pair replay lost a CIC coordinate"))
            base, factors = _CH._stencil1d(st.shape, f)
            weight = scale * Q(ps.weight[i])
            for o in eachindex(factors)
                node = _CH._wrapped_cell(base + o - 1, n)
                contribution = weight * Q(factors[o])
                expected[node] += contribution
                magnitude[node] += abs(contribution)
            end
        end
    end
    all(
        i -> abs(Q(saved.fields.rho[i]) - expected[i]) <= limit * magnitude[i],
        eachindex(expected),
    ) || throw(
        ArgumentError("CUDA electrostatic saved pair charge exceeds its deposition roundoff bound"),
    )
    return nothing
end

function _ces_photo_host_source(s, st, policy)
    record = s.photo_source
    _ch_keys(record, (:phase, :lifetimes))
    _ch_host_vector(record.lifetimes, _CESPhotoRecord, policy.capacity)
    seen = falses(policy.capacity)
    for (index, (depth, slot)) in enumerate(record.lifetimes)
        _ch_supported(depth) &&
            depth >= 0x1p-54 &&
            1 <= slot <= policy.capacity &&
            !seen[Int(slot)] &&
            (index == 1 || _ces_photo_order(record.lifetimes[index-1], record.lifetimes[index])) ||
            throw(
                ArgumentError(
                    "CUDA electrostatic checkpoint optical lifetimes or neutral IDs differ",
                ),
            )
        seen[Int(slot)] = true
    end
    _ces_pair_host_inventory(st, s, policy, record.phase, record.lifetimes)
    return nothing
end

function _ces_host_state(s, st)
    policy = _ces_pair_supply(st.configuration)
    photo = _ces_photo_config(st.configuration)
    cfg = _ces_coulomb(st.configuration)
    cross = _ces_cross_channel(cfg)
    keys = if cfg !== nothing
        (_CES_PAYLOAD_KEYS..., :coulomb_source)
    elseif _ces_bath(st.configuration) !== nothing
        (_CES_PAYLOAD_KEYS..., :bath_source)
    elseif policy !== nothing
        (_CES_PAYLOAD_KEYS..., :pair_source)
    elseif photo !== nothing
        (_CES_PAYLOAD_KEYS..., :photo_source)
    else
        _CES_PAYLOAD_KEYS
    end
    _ch_keys(s, keys)
    s.integrator === :cuda_electrostatic_d1 &&
        s.schema === _ces_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported CUDA electrostatic checkpoint family, schema or phase"))
    expected = st.configuration
    if cfg !== nothing &&
       haskey(cfg, :self_rotation) &&
       typeof(s.configuration) !== typeof(expected)
        # A historical D1 record has no rotation field. Keep every other
        # type and value bound, and require exact device replay below.
        original = Base.structdiff(cfg, NamedTuple{(:self_rotation,)})
        expected = merge(expected, (; coulomb = original))
    end
    typeof(s.configuration) === typeof(expected) && isequal(s.configuration, expected) ||
        throw(ArgumentError("CUDA electrostatic checkpoint fixed configuration differs"))
    n = only(st.g.n)
    dx, expected = _ces_metadata(st.g.n, st.g.L)
    _ch_host_vector(s.poisson_multiplier, ComplexF64, n)
    isequal(dx, st.g.dx) && isequal(s.poisson_multiplier, expected) ||
        throw(ArgumentError("CUDA electrostatic checkpoint Poisson metadata differs"))
    _ces_phase(s.initialized, s.time, s.step, s.last_dt, st.dt)
    _ces_bath_phase(st, get(s, :bath_source, nothing), s.step)
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("CUDA electrostatic checkpoint runtime provenance must be strings"))
    s.species isa Vector && length(s.species) == length(st.species) ||
        throw(ArgumentError("CUDA electrostatic checkpoint population count differs"))
    source = get(s, :coulomb_source, nothing)
    bath = _ces_bath(st.configuration)
    bath_has_weight = false
    if cfg !== nothing
        _ch_keys(source, (:phase, :before))
        source.before isa Vector && length(source.before) == length(s.species) ||
            throw(ArgumentError("CUDA electrostatic Coulomb checkpoint population order differs"))
    end
    _ch_keys(s.fields, (:rho, :Ex))
    fields = (s.fields.rho, s.fields.Ex)
    foreach(a -> _ch_host_vector(a, Float64, n), fields)
    _ch_host_supported(fields)
    arrays = AbstractArray[fields..., s.poisson_multiplier]
    for (i, ps) in enumerate(s.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        ps.q isa Float64 &&
            ps.m isa Float64 &&
            isequal((ps.q, ps.m), st.configuration.species[i]) ||
            throw(ArgumentError("CUDA electrostatic checkpoint original particle factors differ"))
        ps.weight isa Vector{Float64} ||
            throw(ArgumentError("CUDA electrostatic checkpoint needs ordinary Float64 weights"))
        count = length(ps.weight)
        0 <= count <= _CH_INDEX_LIMIT || throw(
            ArgumentError("CUDA electrostatic checkpoint particle count exceeds its index domain"),
        )
        ps.x isa Tuple{Vector{Float64}} && ps.v isa NTuple{3,Vector{Float64}} || throw(
            ArgumentError(
                "CUDA electrostatic checkpoint particle coordinates have incorrect storage",
            ),
        )
        physical = (ps.x..., ps.v..., ps.weight)
        foreach(a -> _ch_host_vector(a, Float64, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < only(st.g.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("CUDA electrostatic checkpoint positions or weights are invalid"))
        append!(arrays, (physical..., ps.id, ps.tag))
        if bath !== nothing && !_ces_bath_identity(bath.coefficients[i])
            bath_has_weight |= any(>(0), ps.weight)
        end
        if cfg !== nothing
            before = source.before[i]
            (before !== nothing) == _ces_coulomb_active(cfg, i) ||
                throw(ArgumentError("CUDA electrostatic Coulomb checkpoint active rows differ"))
            if before !== nothing
                before isa NTuple{3,Vector{Float64}} || throw(
                    ArgumentError("CUDA electrostatic Coulomb opening velocity layout differs"),
                )
                foreach(a -> _ch_host_vector(a, Float64, count), before)
                _ch_host_supported(before)
                all(>(0), ps.weight) && (
                    _ces_stochastic_weights(cfg) ||
                    isempty(ps.weight) ||
                    all(==(first(ps.weight)), ps.weight)
                ) || throw(
                    ArgumentError(
                        "CUDA electrostatic Coulomb weights violate the configured policy",
                    ),
                )
                iszero(s.step) &&
                    !isequal(before, ps.v) &&
                    throw(ArgumentError("unadvanced CUDA Coulomb opening velocities differ"))
                append!(arrays, before)
            end
        end
    end
    if bath !== nothing && !bath_has_weight
        isequal(s.bath_source, _ces_zero_bath(s.bath_source.epoch)) ||
            throw(ArgumentError("CUDA electrostatic bath without active weight has a transfer"))
    end
    if cfg !== nothing
        _ces_validate_coulomb(cfg, source.phase, s.step, s.species, n)
    end
    if cross !== nothing && !_ces_stochastic_weights(cfg)
        a, b = map(i -> s.species[i].weight, cross.species)
        (isempty(a) || isempty(b) || first(a) == first(b)) || throw(
            ArgumentError("CUDA electrostatic checkpoint lacks a common cross Coulomb weight"),
        )
    end
    policy === nothing || _ces_pair_host_inventory(st, s, policy, s.pair_source)
    if photo !== nothing
        _ces_photo_host_source(s, st, photo)
        push!(arrays, s.photo_source.lifetimes)
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("CUDA electrostatic checkpoint arrays must be independent"))
    end
    return nothing
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDAElectrostatic) = _ces_host_state(s, st)

function _ces_snapshot_locked(st, species; checkpoint = false)
    return _ces_scope(st) do
        _ces_boundary(st, species)
        multiplier = _ces_check_multiplier(st)
        saved = (
            integrator = :cuda_electrostatic_d1,
            schema = _ces_schema(st),
            configuration = st.configuration,
            poisson_multiplier = multiplier,
            phase = :synchronized_integer,
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            species = [_ch_host_particle(ps) for ps in species],
            fields = (rho = Array(st.fields.rho), Ex = Array(st.fields.Ex)),
            runtime = _ch_runtime(st),
        )
        st.bath === nothing || (saved = merge(saved, (bath_source = st.bath,)))
        if st.photo_stock !== nothing
            phase = st.pair_supply
            cfg = _ces_photo_config(st.configuration)
            old, born = _ces_photo_counts(st, st.photo_stock, cfg, phase.last_opening, st.time)
            born == phase.born && born - old == phase.last_born || throw(
                ArgumentError(
                    "CUDA electrostatic live photoionization clock differs from its lifetimes",
                ),
            )
            source = (phase = phase, lifetimes = Array(st.photo_stock.lifetimes))
            saved = merge(saved, (photo_source = source,))
        elseif st.pair_supply !== nothing
            saved = merge(saved, (pair_source = st.pair_supply,))
        end
        if st.coulomb !== nothing
            before = map(st.motion) do motion
                work = motion.coulomb
                return work === nothing ? nothing : map(Array, work.before)
            end
            saved = merge(saved, (coulomb_source = (phase = st.coulomb, before = before),))
        end
        _ces_host_state(saved, st)
        if checkpoint
            st.pair_supply === nothing || _ces_pair_charge_replay(st, saved, st.pair_supply)
            st.coulomb === nothing ||
                _ces_replay_coulomb!(st, saved, species, st.motion, st.coulomb)
            _ces_replay_fields!(st, st.fields, species, st.pair_supply)
        end
        saved
    end
end

"""
    cuda_electrostatic_host_snapshot(st, species=st.species)

Synchronize and explicitly copy the complete accepted CUDA electrostatic phase
to detached host arrays. No field solve or velocity change occurs.
"""
function _CH.cuda_electrostatic_host_snapshot(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _ces_snapshot_locked(st, species)
    finally
        _ces_release(st)
    end
end

"""
    cuda_electrostatic_host_diagnostics(st, species=st.species)

Use an explicit synchronized host snapshot to report kinetic and electric
energy, the raw DC and even-grid Nyquist charge that the Poisson solve projects,
and the Gauss residual of the represented electric field after that projection.
"""
function _CH.cuda_electrostatic_host_diagnostics(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    s = _CH.cuda_electrostatic_host_snapshot(st, species)
    populations = _CH.ParticleSet{1,Float64}[
        _CH.ParticleSet{1,Float64}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    Q = _CH._exact_rational
    g = _CH.FourierGrid(s.configuration.n, s.configuration.L)
    rho, Ex = s.fields.rho, s.fields.Ex
    n = length(rho)
    dx = Q(only(g.dx))
    mean_charge = _CH._exact_float_sum(rho) / n
    nyquist = iseven(n) ? sum(i -> isodd(i) ? Q(rho[i]) : -Q(rho[i]), eachindex(rho)) / n : nothing
    divergence = similar(Ex)
    _CH.gradient!((divergence,), Ex, g)
    all(isfinite, divergence) || throw(
        ArgumentError("stored electrostatic field has an unrepresentable diagnostic gradient"),
    )
    error = maximum(eachindex(rho)) do i
        projected = Q(rho[i]) - mean_charge
        if nyquist !== nothing
            projected -= isodd(i) ? nyquist : -nyquist
        end
        abs(Q(divergence[i]) - projected)
    end
    kinetic = _CH._kinetic_energy_rational(populations)
    electric = dx * _CH._field_square_sum_exact((Ex,)) / 2
    report = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        electric_energy = electric,
        total_energy = kinetic + electric,
        integrated_grid_charge = mean_charge * n * dx,
        projected_mean_charge = mean_charge,
        projected_nyquist_charge = nyquist,
        electric_mean = _CH._exact_float_sum(Ex) / n,
        projected_gauss_error = error,
    )
    haskey(s, :coulomb_source) && return _ces_coulomb_report(s, report, kinetic)
    return _ces_source_report(s, report)
end

function _ces_source_report(s, report)
    haskey(s, :bath_source) && (report = merge(report, (bath_source = s.bath_source,)))
    if haskey(s, :photo_source)
        source, policy = s.photo_source, s.configuration.photoionization
        phase = source.phase
        last = (phase.born-phase.last_born+1):phase.born
        return merge(
            report,
            (
                photoionization = merge(
                    phase,
                    (
                        remaining = policy.capacity - phase.born,
                        last_transfer = _ces_photo_transfer(
                            policy,
                            s.species,
                            source.lifetimes,
                            last,
                        ),
                        total_transfer = _ces_photo_transfer(
                            policy,
                            s.species,
                            source.lifetimes,
                            1:phase.born,
                        ),
                    ),
                ),
            ),
        )
    end
    if haskey(s, :pair_source)
        source, policy = s.pair_source, s.configuration.pair_supply
        return merge(
            report,
            (
                pair_source = merge(
                    source,
                    (
                        remaining = policy.capacity - source.born,
                        last_transfer = _ces_pair_transfer(policy, s.species, source.last_born),
                        total_transfer = _ces_pair_transfer(policy, s.species, source.born),
                    ),
                ),
            ),
        )
    end
    return report
end

function _ces_restore_coulomb!(st, saved, restored, motion)
    source = get(saved, :coulomb_source, nothing)
    source === nothing && return nothing
    for (candidate, before) in zip(motion, source.before)
        before === nothing && continue
        foreach(copyto!, candidate.coulomb.before, before)
    end
    return _ces_replay_coulomb!(st, saved, restored, motion, source.phase)
end

# A finite velocity or receipt can disagree with the last accepted kick.
# Replay in the existing scratch arrays before replacing a readable file.
function _ces_replay_coulomb!(st, saved, restored, motion, phase)
    if !iszero(saved.step)
        step = _CH._counter_cell_word("CUDA electrostatic Coulomb replay", saved.step, 1)
        changes =
            _ces_coulomb_changes!(st, restored, motion, step, phase.transfer.epoch; replay = true)
        isequal(first(changes.delta), phase.transfer.last_work) &&
            isequal(Base.tail(changes.delta), phase.transfer.last_momentum) &&
            changes.pairs == phase.pair_events &&
            changes.triplets == phase.triplets ||
            throw(ArgumentError("CUDA electrostatic Coulomb checkpoint receipt differs on replay"))
        if changes.cross_delta !== nothing
            recorded = map(k -> (k.last_work, k.last_momentum...), phase.cross.transfer)
            isequal(changes.cross_delta, recorded) &&
                changes.cross_pairs == phase.cross.pair_events || throw(
                ArgumentError(
                    "CUDA electrostatic checkpoint cross Coulomb receipt differs on replay",
                ),
            )
        end
    end
    return phase
end

# Replay admits differences in the order of the positive Float64 scatter.
# Intersect each range with the representable results of the forward solve
# *before* applying the next operation. E.g. a subnormal charge increment
# is still invalid when a large background rounds it out of the sum.
function _ces_charge_interval!(status, lower, upper, raw, q::T, volume, delta, count) where {T}
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = raw[i]
            iszero(value) && return nothing
            if !isfinite(value) && iszero(delta)
                _ch_flag!(status, 5, i, 1)
                return nothing
            end
            lo = CUDA.mul_rn(min(value, floatmax(Float64)), 1.0 - delta)
            hi = CUDA.mul_rn(value, 1.0 + delta)
            # A nonzero raw sum requires a positive normal density and
            # nonzero q requires a normal increment. Either endpoint may
            # fall outside this domain even for a valid saved state.
            a = max(floatmin(T), T(CUDA.div_rn(lo, Float64(volume))))
            b = min(floatmax(T), T(CUDA.div_rn(hi, Float64(volume))))
            l = max(floatmin(T), CUDA.mul_rn(abs(q), a))
            u = min(floatmax(T), CUDA.mul_rn(abs(q), b))
            if !(a <= b && l <= u)
                _ch_flag!(status, 5, i, 1)
                return nothing
            end
            x, y = q < 0 ? (-u, -l) : (l, u)
            first = max(-floatmax(T), CUDA.add_rn(lower[i], x))
            last = min(floatmax(T), CUDA.add_rn(upper[i], y))
            # Exact cancellation is admissible. Move a subnormal endpoint
            # inward to the nearest supported number on that side.
            if !_ch_supported(first) && isfinite(first)
                first = signbit(first) ? zero(T) : floatmin(T)
            end
            if !_ch_supported(last) && isfinite(last)
                last = signbit(last) ? -floatmin(T) : zero(T)
            end
            first <= last || _ch_flag!(status, 5, i, 1)
            lower[i], upper[i] = first, last
        end
    end
    return nothing
end

function _ces_check_charge!(status, lower, upper, saved, count)
    i = _ch_index()
    if i <= count
        @inbounds lower[i] <= saved[i] <= upper[i] || _ch_flag!(status, 8, i, 1)
    end
    return nothing
end

function _ces_replay_charge!(st, species, saved)
    n, L, dx = only(st.g.n), only(st.g.L), only(st.g.dx)
    lower, upper = st.candidate.rho, st.candidate.Ex
    fill!(lower, st.background)
    fill!(upper, st.background)
    fill!(st.status, Int64(0))
    label = "electrostatic checkpoint charge replay"
    for ps in species
        (_ch_zero(ps.q) || isempty(ps.weight)) && continue
        fill!(st.raw, 0.0)
        rows = length(ps.weight)
        _ch_enqueue!(
            st,
            label,
            _ces_deposit!,
            rows,
            st.raw,
            only(ps.x),
            ps.weight,
            L,
            dx,
            n,
            st.shape,
        )
        # A narrow periodic grid can visit a node twice. Up to two
        # additions are order independent. For larger sums k*eps < 1e-6,
        # so (1+gamma_k)/(1-gamma_k) <= 1+2k*eps with u=eps/2.
        k = cld(_CH.width(st.shape), n) * rows
        delta = k <= 2 ? 0.0 : 2k * eps(Float64)
        _ch_enqueue!(st, label, _ces_charge_interval!, n, lower, upper, st.raw, ps.q, dx, delta)
    end
    _ch_enqueue!(st, label, _ces_check_charge!, n, lower, upper, saved)
    _ch_status!(st.status, st.stream, label)
end

function _ces_pair_field_replay!(status, replayed, saved, count)
    i = _ch_index()
    if i <= count
        @inbounds isequal(replayed[i], saved[i]) || _ch_flag!(status, 8, i, 3)
    end
    return nothing
end

function _ces_replay_fields!(st, fields, species, pair_supply)
    # Paired births already have an independent charge check that accounts
    # for coincident rows. Always use the original charge for the field solve.
    pair_supply === nothing && _ces_replay_charge!(st, species, fields.rho)
    _ces_poisson!(st, st.candidate.Ex, fields.rho)
    _ch_launch!(
        st,
        "electrostatic checkpoint Poisson replay",
        _ces_pair_field_replay!,
        only(st.g.n),
        st.candidate.Ex,
        fields.Ex,
    )
end

function _ces_restore!(st, species, s)
    prepared = _ces_scope(st) do
        _ces_storage(st, species; bound = false)
        _ces_host_state(s, st)
        saved = deepcopy(s)
        _ces_host_state(saved, st)
        photo = get(saved, :photo_source, nothing)
        pair_supply = photo === nothing ? get(saved, :pair_source, nothing) : photo.phase
        pair_supply === nothing || _ces_pair_charge_replay(st, saved, pair_supply)
        photo_stock = photo === nothing ? nothing : _ces_restore_photo_stock(st, photo, saved)
        _ces_check_multiplier(st)
        restored = _ch_restore_particles(saved.species)
        counts = Int[length(ps.weight) for ps in restored]
        motion = _ces_allocate_motion(st.configuration, counts)
        fields = _CUDAESFields(
            _ch_device_vector(saved.fields.rho),
            _ch_device_vector(saved.fields.Ex),
        )
        arrays = Any[_ces_owned(st)..., _ces_arrays(fields)...]
        if photo_stock !== nothing
            push!(arrays, photo_stock.lifetimes, photo_stock.counts)
        end
        pair_prefix = if pair_supply === nothing
            nothing
        else
            prefix = _ces_pair_prefix(restored, pair_supply.initial_counts)
            for leaves in prefix
                append!(arrays, leaves)
            end
            prefix
        end
        for (ps, w) in zip(restored, motion)
            append!(arrays, _ch_particle_leaves(ps))
            append!(arrays, _ces_arrays(w))
        end
        _ch_independent(arrays)
        _ces_particle_values(st, restored)
        _ch_launch!(
            st,
            "restored electrostatic fields",
            _ch_vector_values!,
            only(st.g.n),
            _ces_arrays(fields),
        )
        coulomb = _ces_restore_coulomb!(st, saved, restored, motion)
        binding = [_ch_binding(ps) for ps in restored]
        if pair_supply !== nothing
            openings = Tuple(count - pair_supply.last_born for count in counts)
            if photo_stock === nothing
                _ces_pair_apply!(st, binding, pair_supply, openings, Val(true))
            else
                _ces_photo_apply!(st, binding, pair_supply, openings, photo_stock, Val(true))
                _ces_pair_inventory(st, restored, pair_supply, pair_prefix, photo_stock.lifetimes)
            end
        end
        _ces_replay_fields!(st, fields, restored, pair_supply)
        CUDA.synchronize(st.stream)
        (;
            fields,
            motion,
            counts,
            binding,
            time = saved.time,
            step = saved.step,
            last_dt = saved.last_dt,
            bath = get(saved, :bath_source, nothing),
            coulomb,
            pair_supply,
            pair_prefix,
            photo_stock,
        )
    end
    return _ces_commit!(st, prepared)
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        saved = _ces_snapshot_locked(st, species; checkpoint = true)
        return _CH._save_checkpoint(path, st, saved)
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAElectrostatic, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ces_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        saved = _ces_snapshot_locked(st, species; checkpoint = true)
        return _CH._archive_run(path, st, saved; kwargs...)
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_ResidentCUDAElectrostatic, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ces_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end

function _ces_coulomb_report(s, report, kinetic, closing = s.species)
    source = s.coulomb_source
    # Only velocities change during scattering. Use the velocity at
    # that stage boundary so inactive populations cancel exactly.
    opening = map(closing, source.before) do ps, before
        (; ps.m, ps.weight, v = something(before, ps.v))
    end
    work = kinetic - _CH._kinetic_energy_rational(opening)
    momentum = map(-, _CH._momentum_rational(closing), _CH._momentum_rational(opening))
    exact = (last_exact_work = work, last_exact_momentum = momentum)
    receipts = merge(source.phase, exact)
    if haskey(source.phase, :cross)
        policy = s.configuration.coulomb.cross
        cross = merge((species = policy.species,), source.phase.cross)
        _des_cross_reuse(policy) && (cross = merge(cross, (pairing = :reuse,)))
        receipts = merge(receipts, (; cross))
    end
    return merge(report, (coulomb_source = receipts,))
end
