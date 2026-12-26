# Bounded shared ownership for actual-pencil ES/EM Coulomb composition.

_pencil_collision_owned(inner) = inner._layout.by_rank[inner._layout.rank]
_pencil_collision_cells(inner) = prod(length, _pencil_collision_owned(inner))

const _PENCIL_SHA_COLLISION_POLICY = :sha256_cell_channel_counter_v1
const _PENCIL_PHILOX_COLLISION_POLICY = :philox4x32_10_cell_channel_counter_v1
_pencil_collision_seed_algorithm(st) = st.stream_policy

# Only a shared seed keys the draws to global cells. The stock generators belong to ranks. Hashing
# with SHA-256 takes most of the time of a collision, but it has no limit of cells and steps.
function _pencil_collision_stream_policy(policy, seed, grid, populations)
    if seed === nothing
        policy === nothing || throw(ArgumentError("collision_stream requires collision_seed"))
        return :rank_generators
    end
    policy === nothing && (policy = _PENCIL_PHILOX_COLLISION_POLICY)
    policy isa Symbol &&
        policy in (_PENCIL_SHA_COLLISION_POLICY, _PENCIL_PHILOX_COLLISION_POLICY) ||
        throw(ArgumentError("unknown global collision stream policy"))
    if policy === _PENCIL_PHILOX_COLLISION_POLICY
        cells = prod(BigInt, grid.n)
        HybridPlasmaPIC._counter_cell_word("global cell count", cells, 1)
        populations <= HybridPlasmaPIC._COUNTER_CELL_MAX_SPECIES ||
            throw(ArgumentError("Philox collision streams support at most 65535 species"))
    end
    return policy
end

function _pencil_collision_validate_count(st, count)
    if _pencil_collision_seed_algorithm(st) === _PENCIL_PHILOX_COLLISION_POLICY
        HybridPlasmaPIC._counter_cell_word("source step", count, 0)
    end
    return nothing
end

# Nine big-endian UInt64 words: domain, seed, solver, epoch, source count,
# global cell, species a, species b and draw-block ordinal.
mutable struct _PencilCollisionCounter
    key::Vector{UInt8}
    digest::Vector{UInt8}
    block::UInt64
    slot::Int
end

struct _PencilGlobalCollisions{R}
    owned::NTuple{3,UnitRange{Int}}
    shape::NTuple{3,Int}
    counter::R
end

function _pencil_collision_encode!(bytes, slot, word::UInt64)
    offset = 8 * (slot - 1)
    @inbounds for i = 1:8
        bytes[offset+i] = UInt8((word >> (8 * (8 - i))) & 0xff)
    end
    return nothing
end

function _pencil_collision_word!(rng::_PencilCollisionCounter)
    if rng.slot == 4
        rng.block == typemax(UInt64) &&
            throw(ArgumentError("global collision stream exhausted its draw counter"))
        _pencil_collision_encode!(rng.key, 9, rng.block)
        rng.digest = HybridPlasmaPIC.SHA.sha256(rng.key)
        rng.block += UInt64(1)
        rng.slot = 0
    end
    offset = 8 * rng.slot
    value = zero(UInt64)
    @inbounds for i = 1:8
        value = (value << 8) | UInt64(rng.digest[offset+i])
    end
    rng.slot += 1
    return value
end

function HybridPlasmaPIC.Random.rand(rng::_PencilCollisionCounter, indices::UnitRange{Int})
    span = UInt64(length(indices))
    # Discard the partial residue block at the low end of the UInt64 interval.
    cutoff = mod(zero(UInt64) - span, span)
    word = _pencil_collision_word!(rng)
    while word < cutoff
        word = _pencil_collision_word!(rng)
    end
    return first(indices) + Int(mod(word, span))
end

HybridPlasmaPIC.Random.rand(rng::_PencilCollisionCounter, ::Type{Float32}) =
    ldexp(Float32(_pencil_collision_word!(rng) >> 40), -24)
HybridPlasmaPIC.Random.rand(rng::_PencilCollisionCounter, ::Type{Float64}) =
    ldexp(Float64(_pencil_collision_word!(rng) >> 11), -53)

function HybridPlasmaPIC.Random.randn(
    rng::_PencilCollisionCounter,
    ::Type{T},
) where {T<:Union{Float32,Float64}}
    u = HybridPlasmaPIC.Random.rand(rng, Float64)
    while iszero(u)
        u = HybridPlasmaPIC.Random.rand(rng, Float64)
    end
    phase = HybridPlasmaPIC.Random.rand(rng, Float64)
    return T(sqrt(-2 * log(u)) * cospi(2 * phase))
end

function _pencil_sha_collision_counter(seed, family, epoch, next_step)
    counter = _PencilCollisionCounter(zeros(UInt8, 72), UInt8[], zero(UInt64), 4)
    prefix = (UInt64(0x48504943434f4c31), seed, family, epoch, UInt64(next_step))
    for (i, word) in enumerate(prefix)
        _pencil_collision_encode!(counter.key, i, word)
    end
    return counter
end

function _pencil_collision_scheduler(st, next_step, family::UInt64)
    seed = st.collision_seed
    seed === nothing && return nothing
    layout = st.inner._layout
    owned = layout.by_rank[layout.rank]
    epoch = st.collision_epoch
    counter = if _pencil_collision_seed_algorithm(st) === _PENCIL_PHILOX_COLLISION_POLICY
        # The collision scheduler resets this adapter before each cell/channel draw.
        stream = HybridPlasmaPIC._counter_cell_stream(seed, family, epoch, next_step, 1, 1, 1)
        HybridPlasmaPIC._CounterCellRNG(stream)
    else
        _pencil_sha_collision_counter(seed, family, epoch, next_step)
    end
    return _PencilGlobalCollisions(owned, st.g.n, counter)
end

function HybridPlasmaPIC._coulomb_cell_rng(policy::_PencilGlobalCollisions, rng, cell, a, b)
    owned = policy.owned
    local_coords = CartesianIndices(map(length, owned))[cell]
    coords = ntuple(d -> first(owned[d]) + (local_coords[d] - 1), 3)
    global_cell = LinearIndices(policy.shape)[coords...]
    return _pencil_collision_cell_counter!(policy.counter, global_cell, a, b)
end

function _pencil_collision_cell_counter!(counter::_PencilCollisionCounter, global_cell, a, b)
    for (i, word) in enumerate((global_cell, a, b))
        _pencil_collision_encode!(counter.key, 5 + i, UInt64(word))
    end
    counter.block = zero(UInt64)
    counter.slot = 4
    return counter
end

function _pencil_collision_cell_counter!(
    counter::HybridPlasmaPIC._CounterCellRNG,
    global_cell,
    a,
    b,
)
    stream = counter.stream
    counter.stream =
        HybridPlasmaPIC._counter_cell_stream(stream.key, stream.step, global_cell, a, b)
    counter.cursor = HybridPlasmaPIC._counter_cursor()
    return counter
end

function _pencil_collision_sort_ids!(bins, ids)
    for cell in eachindex(bins.cursor)
        first, last = bins.offset[cell], bins.offset[cell+1] - 1
        first < last || continue
        sort!(view(bins.index, first:last); by = i -> ids[i])
        for i = (first+1):last
            ids[bins.index[i-1]] != ids[bins.index[i]] || throw(
                ArgumentError(
                    "global collision stream requires distinct particle IDs per species and cell",
                ),
            )
        end
    end
    return nothing
end

function HybridPlasmaPIC._coulomb_prepare_cell_order!(::_PencilGlobalCollisions, work, species)
    for (bins, ps) in zip(work.populations, species)
        _pencil_collision_sort_ids!(bins, ps.id)
    end
    return nothing
end

function _pencil_collision_resolve_seed(rng, seed)
    if seed === nothing
        rng isa Union{HybridPlasmaPIC.Random.Xoshiro,HybridPlasmaPIC.Random.MersenneTwister} ||
            throw(
                ArgumentError("distributed collisional PIC requires a stock rng or collision_seed"),
            )
        HybridPlasmaPIC._validate_collisional_rng(rng)
        return nothing
    end
    rng === nothing || throw(ArgumentError("choose only one of rng and collision_seed"))
    seed isa Integer && !(seed isa Bool) && 0 <= seed <= typemax(UInt64) ||
        throw(ArgumentError("collision_seed must be an integer in the UInt64 range"))
    return UInt64(seed)
end

_pencil_collision_stream_config(rng, seed, policy) = seed === nothing ? typeof(rng) : (policy, seed)

function _pencil_collision_next_epoch(st)
    st.collision_seed === nothing && return zero(UInt64)
    st.phase === :uninitialized && return st.collision_epoch
    return Base.checked_add(st.collision_epoch, UInt64(1))
end

function _pencil_collision_prepare_rng!(st, active)
    active && st.rng !== nothing && copy!(st.candidate_rng, st.rng)
    return nothing
end

function _pencil_collision_commit_rng!(st, active)
    active && st.rng !== nothing && copy!(st.rng, st.candidate_rng)
    return nothing
end

function _pencil_collision_apply!(st, species, dt, next_step, family, active::Bool)
    active || return nothing
    # The periodic floor cell also assigns particles to ranks, so each particle lies in the
    # owned box. LinearIndices rejects any other cell.
    owned = _pencil_collision_owned(st.inner)
    strides = HybridPlasmaPIC._particle_cell_strides(st.g.n)
    global_cells, local_cells = CartesianIndices(st.g.n), LinearIndices(map(length, owned))
    function local_cell(ps, p)
        cell = global_cells[HybridPlasmaPIC._particle_linear_cell(ps, st.g, p, strides)]
        return local_cells[ntuple(d -> cell[d] - first(owned[d]) + 1, 3)...]
    end
    HybridPlasmaPIC._collide_coulomb_prepared!(
        species,
        st.g.dx,
        dt,
        st.epsilon0,
        st.weight_to_number,
        st.u_floor,
        st.angle_law === :exact_mean,
        st.coulomb_log,
        st.candidate_rng,
        st.workspace,
        local_cell,
        _pencil_collision_scheduler(st, next_step, family),
    )
    for ps in species
        HybridPlasmaPIC._require_finite_particle_velocities(ps, "distributed Coulomb collision")
    end
    return nothing
end

function _pencil_collision_diagnostics(st)
    result = (
        split_policy = :field_then_coulomb,
        source_time = st.source_time,
        source_count = st.source_count,
    )
    st.collision_seed === nothing && return result
    stream = (
        policy = _pencil_collision_seed_algorithm(st),
        seed = st.collision_seed,
        epoch = st.collision_epoch,
    )
    return merge(result, (collision_stream = stream,))
end

# The prepared kernel resizes its marker buffers after migration. Its offset and cursor
# arrays have fixed cell counts, and no scratch array may overlap public storage.
function _pencil_collision_storage(st, values)
    HybridPlasmaPIC._validate_coulomb_workspace(
        st.workspace,
        st.species,
        eltype(st.g.L),
        _pencil_collision_cells(st.inner),
        st.coulomb_log,
    )
    st.rng === nothing && return nothing
    buffers = HybridPlasmaPIC._collisional_rng_buffers
    for rng in (st.rng, st.candidate_rng)
        HybridPlasmaPIC._validate_collisional_rng_storage(rng)
        for array in buffers(rng)
            HybridPlasmaPIC._validate_coulomb_work_array(array, st.species, st.coulomb_log)
            for work in st.workspace.populations
                HybridPlasmaPIC._require_coulomb_work_independent(array, work)
            end
        end
    end
    if values
        HybridPlasmaPIC._validate_collisional_rng_pair(st.rng, st.candidate_rng, "pencil PIC")
    else
        # Restore replaces stale stream values, but still needs two independent destinations.
        for a in buffers(st.rng), b in buffers(st.candidate_rng)
            HybridPlasmaPIC._require_coulomb_independent(a, b)
        end
    end
    return nothing
end

# A caller can reach the inner model, the charges and the logarithms between two calls. The
# wrapper keeps its own record of them and refuses to continue after a change.
function _pencil_collision_binding(st, species; factors = true)
    length(species) == length(st.species) ||
        throw(ArgumentError("distributed collisional PIC species count is fixed"))
    for (a, ps) in enumerate(species)
        q_m = st.identities[a]
        ps === st.species[a] === st.inner.owners[a] &&
            isequal(st.inner._species_scalars[a], q_m) &&
            (!factors || isequal((ps.q, ps.m), q_m)) ||
            throw(ArgumentError("distributed collisional PIC particle sets and q/m are fixed"))
    end
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("distributed collisional PIC Coulomb logarithms are fixed"))
    return _pencil_collision_storage(st, factors)
end

# During restore the destination particles can be stale. The checkpoint
# configuration binds the original (charge, mass) pairs and logarithms.
_pencil_collision_active(st) =
    HybridPlasmaPIC._coulomb_active(first, st.identities, st.coulomb_log, eltype(st.g.L))

# A failed collective acquisition releases only this call's locally acquired flag.
function _pencil_collision_operation(f, st, context)
    acquired = false
    try
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "exclusive acquisition") do
            Base.Threads.atomic_cas!(st.busy, false, true) && throw(
                ArgumentError("concurrent or reentrant distributed collisional PIC operation"),
            )
            acquired = true
        end
        return f()
    finally
        acquired && (st.busy[] = false)
    end
end

function _pencil_collision_validate_elapsed(st, elapsed, time::T, count, interval) where {T}
    Q = HybridPlasmaPIC._exact_rational
    elapsed isa Rational{BigInt} &&
        0 < denominator(elapsed) <= denominator(Q(nextfloat(zero(T)))) &&
        ispow2(denominator(elapsed)) &&
        isequal(time, HybridPlasmaPIC._from_exact(T, elapsed)) ||
        throw(ArgumentError("Pencil collisional PIC exact time differs from its public clock"))
    iszero(count) && return nothing
    minimum = 2 * floatmin(T)
    minimum <= interval <= st.dt ||
        throw(ArgumentError("Pencil collisional PIC last interval is outside its resolved cap"))
    before = elapsed - Q(interval)
    HybridPlasmaPIC._empic_valid_macro_sum(before, count - 1, T) &&
        before <= (count - 1) * Q(st.dt) &&
        HybridPlasmaPIC._from_exact(T, before) < time ||
        throw(ArgumentError("Pencil collisional PIC last exact interval or source count differs"))
    return nothing
end

function _pencil_collision_step_interval(st, dt, ::Type{T}, context) where {T}
    dt isa Real || throw(ArgumentError("$context dt must be real"))
    h = HybridPlasmaPIC._require_resolved_dt(
        context,
        HybridPlasmaPIC._validated_nonnegative_dt(T, dt; name = context),
    )
    if HybridPlasmaPIC._particle_stored_zero(h)
        iszero(dt) || throw(ArgumentError("$context nonzero dt must survive conversion"))
    elseif st.step_policy === :fixed
        isequal(h, st.dt) || throw(ArgumentError("$context requires its fixed dt"))
    else
        0 < h <= st.dt || throw(ArgumentError("$context interval exceeds its dt cap"))
    end
    return h
end

function _pencil_collision_step_clock(st, dt, ::Type{T}, context) where {T}
    h = _pencil_collision_step_interval(st, dt, T, context)
    if HybridPlasmaPIC._particle_stored_zero(h)
        return h, st.source_time, st.source_count, st.source_elapsed
    end
    if st.step_policy === :fixed
        time, count = HybridPlasmaPIC._validated_step_clock(st.source_time, st.source_count, h)
        elapsed = st.source_elapsed
    else
        elapsed = st.source_elapsed + HybridPlasmaPIC._exact_rational(h)
        time = HybridPlasmaPIC._from_exact(T, elapsed)
        isfinite(time) || throw(ArgumentError("$context time is not representable"))
        count = Base.checked_add(st.source_count, 1)
    end
    time > st.source_time || throw(ArgumentError("$context time must advance"))
    _pencil_collision_validate_count(st, count)
    return h, time, count, elapsed
end

# Common collision payload metadata; family tags and inner schemas stay explicit.
function _pencil_collision_checkpoint_config(st, inner_config, model)
    config = (
        schema = 1,
        model = model,
        split_policy = :field_then_coulomb_v1,
        collision_position_policy = :new_integer,
        collision_velocity_policy = :carried_half,
        collision_cell_policy = :canonical_owned_floor_v1,
        inner_config = inner_config,
        dt = st.dt,
        coulomb_log = copy(st.coulomb_log),
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        angle_law = st.angle_law,
        rng_algorithm = typeof(st.rng),
        runtime = HybridPlasmaPIC._collisional_runtime(),
    )
    if st.collision_seed !== nothing
        algorithm = _pencil_collision_seed_algorithm(st)
        config = merge(
            config,
            (
                schema = algorithm === _PENCIL_PHILOX_COLLISION_POLICY ? 5 : 2,
                rng_algorithm = algorithm,
                collision_seed = st.collision_seed,
                collision_order_policy = :positive_weight_id_order_v1,
            ),
        )
    end
    st.step_policy === :fixed && return config
    return merge(
        config,
        (
            schema = config.schema == 5 ? 6 : config.schema + 2,
            step_policy = :variable,
            clock_policy = :exact_accumulated_intervals_v1,
        ),
    )
end

_pencil_collision_extra_phase(st) = (;)
_pencil_collision_check_endpoint(st, clock, particles, context) = nothing
_pencil_collision_restore_extra!(st, saved) = nothing

function _pencil_collision_checkpoint_phase(st)
    phase = (
        initialized = st.inner.initialized[],
        primed = st.inner.primed[],
        last_dt = st.inner.last_dt[],
        time = st.inner.time[],
        step = st.inner.step[],
        phase = st.phase,
        source_time = st.source_time,
        source_count = st.source_count,
    )
    if st.collision_seed !== nothing
        phase = merge(phase, (collision_epoch = st.collision_epoch,))
    end
    if st.step_policy === :variable
        phase = merge(phase, (source_elapsed = deepcopy(st.source_elapsed),))
    end
    clock = merge(phase, _pencil_collision_extra_phase(st))
    # A clock can agree on every rank and still fail replay. Apply the reader's checks
    # before either a checkpoint or a live transfer replaces a valid destination.
    _pencil_collision_checkpoint_common(clock, st, (;), eltype(st.g.L))
    return clock
end

function _pencil_collision_phase_fields(st, fields)
    if st.collision_seed !== nothing
        fields = (fields..., :collision_epoch)
    end
    if st.step_policy === :variable
        fields = (fields..., :source_elapsed)
    end
    return (fields..., keys(_pencil_collision_extra_phase(st))...)
end

_pencil_collision_checkpoint_elapsed(st, record) =
    st.step_policy === :variable ? deepcopy(record.source_elapsed) : zero(Rational{BigInt})

_pencil_collision_rank_rng_payload(st) = st.rng === nothing ? (;) : (rng = deepcopy(st.rng),)

_pencil_collision_rank_rng_fields(st) = st.rng === nothing ? () : (:rng,)

# The saved generator must have the algorithm of the model and a usable state.
function _pencil_collision_checkpoint_rng(st, record)
    st.rng === nothing && return nothing
    typeof(record.rng) === typeof(st.rng) ||
        throw(ArgumentError("Pencil collisional PIC RNG algorithm differs"))
    HybridPlasmaPIC._validate_collisional_rng(record.rng)
    HybridPlasmaPIC._validate_collisional_rng_storage(record.rng)
    return record.rng
end

# Every rank has accepted the complete state, so nothing here can fail. `clock` is the
# manifest or the clock of a live source.
function _pencil_collision_publish_prepared!(restore_inner!, st, saved, clock)
    if st.rng !== nothing
        copy!(st.rng, saved.rng)
        copy!(st.candidate_rng, saved.rng)
    end
    restore_inner!(st.inner, saved.inner)
    st.source_time = clock.source_time
    st.source_count = clock.source_count
    st.source_elapsed = _pencil_collision_checkpoint_elapsed(st, clock)
    st.collision_epoch = get(clock, :collision_epoch, zero(UInt64))
    _pencil_collision_restore_extra!(st, clock)
    st.phase = :ready
    return st
end

# Stock rank streams cannot be split or merged across a changed pencil layout.
# The declared policy derives one fresh stream per destination rank from the
# saved generation; identical ordered ownership resumes the saved streams.
const _PENCIL_RANK_STREAM_REDISTRIBUTION = :sha256_destination_rank_reseed_v1
const _PENCIL_RANK_STREAM_DOMAIN = "HybridPlasmaPIC rank stream redistribution v1"

# Pure admission, evaluated inside the checkpoint agreement before any IO.
function _pencil_collision_redistribution_policy(st, repartition::Bool, policy)
    name = _PENCIL_RANK_STREAM_REDISTRIBUTION
    if !(policy === nothing || policy === name)
        throw(ArgumentError("rng_redistribution must be nothing or :$name"))
    elseif !repartition && policy !== nothing
        throw(ArgumentError("rng_redistribution applies only with repartition=true"))
    elseif repartition && st.collision_seed !== nothing && policy !== nothing
        throw(ArgumentError("global collision_seed repartition takes no rng_redistribution"))
    elseif repartition && st.collision_seed === nothing && policy === nothing
        throw(ArgumentError("stock-RNG repartition requires rng_redistribution=:$name"))
    end
    return policy
end

# Identical ordered logical ownership: every destination reads only its own
# saved rank file. Memory permutation does not affect collision cells.
function _pencil_collision_same_layout(manifest, layout)
    saved = manifest.inner_config.owned_ranges
    length(saved) == length(layout.by_rank) || return false
    return all(r -> saved[r] == layout.by_rank[r], eachindex(layout.by_rank))
end

# Key bytes: domain, model tag and generation (each NUL-terminated), the raw
# SHA-256 digest of every saved rank file in saved rank order, then big-endian
# UInt64 source rank count, destination rank count and zero-based destination
# rank. The first 16 digest bytes, big-endian, seed the stock algorithm.
function _pencil_collision_redistributed_rng(st, manifest, tag::Symbol)
    layout = st.inner._layout
    key = UInt8[]
    for text in (_PENCIL_RANK_STREAM_DOMAIN, String(tag), manifest.generation)
        append!(key, codeunits(text))
        push!(key, 0x00)
    end
    for rank_digest in manifest.rank_sha256
        append!(key, hex2bytes(rank_digest))
    end
    source_ranks = UInt64(length(manifest.rank_sha256))
    words = (source_ranks, UInt64(length(layout.by_rank)), UInt64(layout.rank - 1))
    tail = zeros(UInt8, 8 * length(words))
    for (slot, word) in enumerate(words)
        _pencil_collision_encode!(tail, slot, word)
    end
    append!(key, tail)
    digest = HybridPlasmaPIC.SHA.sha256(key)
    seed = zero(UInt128)
    for i = 1:16
        seed = (seed << 8) | UInt128(digest[i])
    end
    return typeof(st.rng)(seed)
end

function _pencil_collision_repartition_config(st, config, manifest, label)
    source = manifest.inner_config
    HybridPlasmaPIC._validate_checkpoint_container(source, (:nranks, :owned_ranges))
    ranges = _pencil_checkpoint_source_ranges(source.owned_ranges, st.g.n, source.nranks, label)
    inner = merge(config.inner_config, (nranks = source.nranks, owned_ranges = ranges))
    return merge(config, (inner_config = inner,))
end

# Read the saved ranks that meet the box of this rank. `read_inner` restores the inner model
# from the records nested in the files.
function _pencil_collision_read_ranks(
    st,
    manifest,
    location,
    config,
    phases,
    inner_phases,
    policy,
    read_inner::F,
) where {F}
    label = "Pencil collisional PIC"
    configuration = merge(config, (; manifest.inner_config))
    fields = (keys(configuration)..., :inner, _pencil_collision_rank_rng_fields(st)...)
    inner_manifest = merge(
        manifest.inner_config,
        NamedTuple{inner_phases}(map(name -> getproperty(manifest, name), inner_phases)),
        (; manifest.rank_files, manifest.rank_sha256),
    )
    layout = st.inner._layout
    own_rng = Ref{Any}(nothing)
    function read_rank(path, digest, rank)
        state = _pencil_checkpoint_rank_state(path, digest, policy.label)
        _pencil_checkpoint_rank_header(state, manifest, rank, fields, phases, label)
        _pencil_checkpoint_matches(state, configuration, label)
        stream = _pencil_collision_checkpoint_rng(st, state)
        rank + 1 == layout.rank && (own_rng[] = stream)
        return state.inner
    end
    inner = read_inner(st.inner, inner_manifest, location; read_rank)
    # Pencils that did not change resume the stream of their rank.
    rng = if st.rng === nothing
        nothing
    elseif _pencil_collision_same_layout(manifest, layout)
        own_rng[]
    else
        _pencil_collision_redistributed_rng(st, manifest, policy.tag)
    end
    return (; inner, rng)
end

function _pencil_collision_checkpoint_common(record, st, expected, ::Type{T}) where {T}
    label = "Pencil collisional PIC"
    _pencil_checkpoint_matches(record, expected, label)
    st.collision_seed === nothing ||
        record.collision_epoch isa UInt64 ||
        throw(ArgumentError("global collision checkpoint requires a UInt64 epoch"))
    _pencil_checkpoint_clock(record, T, label)
    record.phase === :ready && record.source_time isa T && record.source_count isa Int ||
        throw(ArgumentError("$label checkpoint requires the typed clock of a completed source"))
    _pencil_collision_checkpoint_field_phase(st, record)
    return _pencil_collision_checkpoint_source_phase(st, record)
end

_pencil_collision_checkpoint_field_phase(st, record) =
    _pencil_pic_phase_values(record.primed, record.last_dt, record.time, record.step)

_pencil_collision_checkpoint_source_phase(st, record) =
    _pencil_collision_checkpoint_matching_clock(st, record)

function _pencil_collision_checkpoint_matching_clock(st, record)
    isequal(record.source_time, record.time) && record.source_count == record.step ||
        throw(ArgumentError("Pencil collisional PIC checkpoint source ledger differs"))
    _pencil_collision_validate_count(st, record.source_count)
    return _pencil_collision_checkpoint_clock(st, record)
end

function _pencil_collision_checkpoint_clock(st, record)
    if st.step_policy === :variable
        return _pencil_collision_validate_elapsed(
            st,
            record.source_elapsed,
            record.source_time,
            record.source_count,
            record.last_dt,
        )
    end
    return _pencil_collision_checkpoint_fixed_clock(st, record)
end

_pencil_collision_checkpoint_fixed_clock(st, record) =
    _pencil_collision_fixed_clock(st, record.source_time, record.source_count, record.last_dt)

# Rank-local and counter streams both start at zero and add one represented
# interval per accepted step, including in the original rank-RNG schema.
function _pencil_collision_fixed_clock(st, time, count, last_dt)
    (count == 0 || isequal(last_dt, st.dt)) ||
        throw(ArgumentError("Pencil collisional PIC fixed interval differs"))
    replayed = HybridPlasmaPIC._fixed_step_replayed_time(st.dt, count)
    isequal(replayed, time) ||
        throw(ArgumentError("Pencil collisional PIC time differs from its source count"))
    return nothing
end
