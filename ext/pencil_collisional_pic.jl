# Bounded shared ownership for actual-pencil ES/EM Coulomb composition.

function _pencil_collision_cells(inner)
    owned = inner._layout.by_rank[inner._layout.rank]
    count = Base.checked_mul(Base.checked_mul(length(owned[1]), length(owned[2])), length(owned[3]))
    Base.checked_add(count, 1)
    return count
end

# The field mover owns particles by their lower-cell anchor for either shape.
# This independent serial floor and rank check admits only complete collision cells.
_pencil_collision_owned(inner) = inner._layout.by_rank[inner._layout.rank]

function _pencil_collision_geometry(g, owned)
    return (;
        g,
        owned,
        strides = HybridPlasmaPIC._particle_cell_strides(g.n),
        global_cells = CartesianIndices(g.n),
        local_cells = LinearIndices(map(length, owned)),
    )
end

function _pencil_collision_cell(geometry, ps, p)
    (; g, owned, strides, global_cells, local_cells) = geometry
    index = HybridPlasmaPIC._particle_linear_cell(ps, g, p, strides)
    cell = global_cells[index]
    _pencil_contains(owned, Tuple(cell)) ||
        throw(ArgumentError("canonical collision cell is not owned by the migrated PIC rank"))
    local_cell = ntuple(d -> cell[d] - first(owned[d]) + 1, 3)
    return local_cells[local_cell...]
end

function _pencil_collision_cell_admission(inner, species, owned = _pencil_collision_owned(inner))
    geometry = _pencil_collision_geometry(inner.g, owned)
    for ps in species, p in eachindex(ps.weight)
        iszero(ps.weight[p]) || _pencil_collision_cell(geometry, ps, p)
    end
    return nothing
end

const _PENCIL_GLOBAL_COLLISION_POLICY = :sha256_cell_channel_counter_v1
const _PENCIL_PHILOX_COLLISION_POLICY = :philox4x32_10_cell_channel_counter_v1
_pencil_collision_seed_algorithm(st) = st.stream_policy

function _pencil_collision_stream_policy(policy, seed, grid, populations)
    policy isa Symbol &&
        policy in (_PENCIL_GLOBAL_COLLISION_POLICY, _PENCIL_PHILOX_COLLISION_POLICY) ||
        throw(ArgumentError("unknown global collision stream policy"))
    if policy === _PENCIL_PHILOX_COLLISION_POLICY
        seed === nothing && throw(ArgumentError("Philox collision streams require collision_seed"))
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

_pencil_collision_rng_buffers(::Nothing) = ()
_pencil_collision_rng_buffers(rng) = HybridPlasmaPIC._collisional_rng_buffers(rng)

function _pencil_collision_prepare_rng!(st, active)
    active && st.rng !== nothing && copy!(st.candidate_rng, st.rng)
    return nothing
end

function _pencil_collision_commit_rng!(st, active)
    active && st.rng !== nothing && copy!(st.rng, st.candidate_rng)
    return nothing
end

function _pencil_collision_apply!(st, species, dt, next_step, family, active::Bool)
    active || return _pencil_collision_cell_admission(st.inner, species)
    # The canonical binning loop locates each positive-weight marker
    # before the first draw. Reuse that lookup for ownership admission.
    geometry = _pencil_collision_geometry(st.g, _pencil_collision_owned(st.inner))
    policy = _pencil_collision_scheduler(st, next_step, family)
    HybridPlasmaPIC._collide_coulomb_prepared!(
        species,
        st.g.dx,
        dt,
        st.epsilon0,
        st.weight_to_number,
        st.u_floor,
        st.coulomb_log,
        st.candidate_rng,
        st.workspace,
        (ps, p) -> _pencil_collision_cell(geometry, ps, p),
        policy,
    )
    st.rng === nothing || HybridPlasmaPIC._validate_collisional_rng(st.candidate_rng)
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

# Register actual pencil/solver roots while retaining the canonical configuration
# traversal, native-resource rejection and serialization/alias semantics.
function _pencil_collision_configuration(inner, extras, configuration)
    return HybridPlasmaPIC._validate_checkpoint_configuration_registered(
        configuration,
    ) do remember, backing, owned
        HybridPlasmaPIC._visit_checkpoint_objects(remember, inner; backing)
        HybridPlasmaPIC._visit_checkpoint_objects(remember, extras; backing)
    end
end

function _pencil_collision_rngs(st; values = true)
    live, candidate = st.rng, st.candidate_rng
    if st.collision_seed !== nothing
        live === nothing && candidate === nothing ||
            throw(ArgumentError("global collision policy cannot retain stock RNG state"))
        return nothing
    end
    live !== candidate ||
        throw(ArgumentError("distributed collisional PIC RNGs must be independent"))
    values && HybridPlasmaPIC._validate_collisional_rng_pair(
        live,
        candidate,
        "distributed collisional PIC",
    )
    for rng in (live, candidate)
        HybridPlasmaPIC._validate_collisional_rng_storage(rng)
        other = rng === live ? candidate : live
        values && _pencil_collision_configuration(
            st.inner,
            (
                st.species,
                st.identities,
                st.busy,
                st.workspace,
                st.coulomb_log,
                st.log_binding,
                HybridPlasmaPIC._collisional_rng_buffers(other),
            ),
            (rng,),
        )
        # Do not register own buffers against the whole RNG; inspect only its
        # read-only seed/history graph to reject self-cache and cross-cache links.
        values && _pencil_collision_configuration(
            st.inner,
            (
                st.species,
                st.identities,
                st.busy,
                st.workspace,
                st.coulomb_log,
                st.log_binding,
                HybridPlasmaPIC._collisional_rng_buffers(live),
                HybridPlasmaPIC._collisional_rng_buffers(candidate),
            ),
            HybridPlasmaPIC._collisional_rng_metadata(rng),
        )
    end
    if !values
        for a in HybridPlasmaPIC._collisional_rng_buffers(live),
            b in HybridPlasmaPIC._collisional_rng_buffers(candidate)

            HybridPlasmaPIC._particle_arrays_mightalias(a, b) &&
                throw(ArgumentError("distributed collisional PIC RNG buffers must be independent"))
        end
    end
    return nothing
end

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

function _pencil_collision_roles(st, writers, readonly, extra = ())
    for populations in (st.species, st.inner._staged, extra), ps in populations
        append!(writers, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    for work in st.workspace.populations
        append!(writers, (work.velocity..., HybridPlasmaPIC._coulomb_index_arrays(work)...))
    end
    for rng in (st.rng, st.candidate_rng)
        append!(writers, _pencil_collision_rng_buffers(rng))
    end
    for i in eachindex(writers)
        for j = 1:(i-1)
            HybridPlasmaPIC._particle_arrays_mightalias(writers[i], writers[j]) && throw(
                ArgumentError("distributed collisional PIC writable storage must be independent"),
            )
        end
        for metadata in readonly
            HybridPlasmaPIC._particle_arrays_mightalias(writers[i], metadata) && throw(
                ArgumentError(
                    "distributed collisional PIC writes must not alias readonly metadata",
                ),
            )
        end
    end
    return nothing
end

# Full incoming values, including read-only seed/history graphs, precede detach.
function _pencil_collision_incoming_configuration(st, inner, logs, rng)
    typeof(rng) === typeof(st.rng) ||
        throw(ArgumentError("Pencil collisional PIC RNG algorithm differs"))
    if rng !== nothing
        HybridPlasmaPIC._validate_collisional_rng(rng)
        HybridPlasmaPIC._validate_collisional_rng_storage(rng)
        # Check original incoming links before detachment can hide them. Old stream
        # values may be stale, but incoming RNG must be detached from both streams.
        _pencil_collision_configuration(
            st.inner,
            (
                inner,
                logs,
                st.species,
                st.identities,
                st.busy,
                st.workspace,
                st.coulomb_log,
                st.log_binding,
                st.rng,
                st.candidate_rng,
            ),
            (rng,),
        )
        _pencil_collision_configuration(
            st.inner,
            (
                inner,
                logs,
                st.species,
                st.identities,
                st.busy,
                st.workspace,
                st.coulomb_log,
                st.log_binding,
                st.rng,
                st.candidate_rng,
                HybridPlasmaPIC._collisional_rng_buffers(rng),
            ),
            HybridPlasmaPIC._collisional_rng_metadata(rng),
        )
    end
    _pencil_collision_configuration(
        st.inner,
        (inner, rng, st.species, st.identities, st.busy, st.workspace, st.rng, st.candidate_rng),
        (logs,),
    )
    return nothing
end

function _pencil_collision_validate_elapsed(st, elapsed, time::T, count, interval) where {T}
    Q = HybridPlasmaPIC._exact_rational
    elapsed isa Rational{BigInt} &&
        0 < denominator(elapsed) <= denominator(Q(nextfloat(zero(T)))) &&
        ispow2(denominator(elapsed)) &&
        isequal(time, HybridPlasmaPIC._from_exact(T, elapsed)) ||
        throw(ArgumentError("Pencil collisional PIC exact time differs from its public clock"))
    if iszero(count)
        iszero(elapsed) ||
            throw(ArgumentError("unstepped Pencil collisional PIC requires zero exact time"))
        return nothing
    end
    minimum = 2 * floatmin(T)
    minimum <= interval <= st.dt ||
        throw(ArgumentError("Pencil collisional PIC last interval is outside its resolved cap"))
    before = elapsed - Q(interval)
    (count - 1) * Q(minimum) <= before <= (count - 1) * Q(st.dt) &&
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
_pencil_collision_prepare_extra(st, phase, inner, context) = (;)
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
    return merge(phase, _pencil_collision_extra_phase(st))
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

_pencil_collision_checkpoint_rng(st, record) = st.rng === nothing ? nothing : record.rng

function _pencil_collision_restore_rng!(st, rng)
    st.rng === nothing && return nothing
    copy!(st.rng, rng)
    copy!(st.candidate_rng, rng)
    return nothing
end

# The caller has validated and detached both bodies. Only stock buffer copies
# and completed physical/clock stores follow.
function _pencil_collision_publish_prepared!(restore_inner!, st, saved, elapsed)
    _pencil_collision_restore_rng!(st, saved.rng)
    restore_inner!(st.inner, saved.inner)
    st.source_time = saved.source_time
    st.source_count = saved.source_count
    st.source_elapsed = elapsed
    st.collision_epoch = saved.collision_epoch
    _pencil_collision_restore_extra!(st, saved)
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
    rng = typeof(st.rng)(seed)
    HybridPlasmaPIC._validate_collisional_rng(rng)
    HybridPlasmaPIC._validate_collisional_rng_storage(rng)
    return rng
end

function _pencil_collision_repartition_config(st, config, manifest, label)
    source = manifest.inner_config
    HybridPlasmaPIC._validate_checkpoint_container(source, (:nranks, :owned_ranges))
    source.nranks isa Int && source.nranks > 0 ||
        throw(ArgumentError("$label saved rank count must be a positive Int"))
    ranges = _pencil_checkpoint_source_ranges(source.owned_ranges, st.g.n, source.nranks, label)
    inner = merge(config.inner_config, (nranks = source.nranks, owned_ranges = ranges))
    return merge(config, (inner_config = inner,))
end

function _pencil_collision_rank_envelope(state, manifest, st, rank, config, phases)
    fields = (keys(config)..., phases..., :rank, :inner, _pencil_collision_rank_rng_fields(st)...)
    HybridPlasmaPIC._validate_checkpoint_container(state, fields)
    length(keys(state)) == length(fields) ||
        throw(ArgumentError("Pencil collisional PIC rank checkpoint contains unsupported fields"))
    _pencil_collision_checkpoint_common(state, st, config, eltype(st.g.L))
    state.rank isa Int && state.rank == rank ||
        throw(ArgumentError("Pencil collisional PIC checkpoint rank mismatch"))
    for name in phases
        isequal(getproperty(state, name), getproperty(manifest, name)) ||
            throw(ArgumentError("Pencil collisional PIC rank phase differs from manifest"))
    end
    return nothing
end

function _pencil_collision_repartition_moments(inner, species)
    charges = HybridPlasmaPIC._pic_collection_charges(inner.g, zero(eltype(inner.g.L)), species)
    count = sum(ps -> BigInt(length(ps.weight)), species; init = BigInt(0))
    return (
        count // BigInt(1),
        charges.particle,
        charges.scale,
        HybridPlasmaPIC._momentum_rational(species)...,
        HybridPlasmaPIC._kinetic_energy_rational(species),
    )
end

function _pencil_collision_repartition(
    st,
    manifest,
    location,
    config,
    phases,
    inner_phases,
    policy,
    remap,
    validate_roles,
)
    inner_manifest = merge(
        manifest.inner_config,
        NamedTuple{inner_phases}(map(name -> getproperty(manifest, name), inner_phases)),
        (rank_files = manifest.rank_files, rank_sha256 = manifest.rank_sha256),
    )
    owned = _pencil_collision_owned(st.inner)
    source_moments = Ref(_pencil_collision_repartition_moments(st.inner, ()))
    layout = st.inner._layout
    # Pure function of the agreed manifest and layout: every rank decides alike.
    exact = _pencil_collision_same_layout(manifest, layout)
    captured = Ref{Union{Nothing,typeof(st.rng)}}(nothing)

    function read_rank(path, digest, rank)
        state = _pencil_checkpoint_rank_state(path, digest, policy.label)
        _pencil_collision_rank_envelope(state, manifest, st, rank, config, phases)
        rng = _pencil_collision_checkpoint_rng(st, state)
        _pencil_collision_incoming_configuration(st, state.inner, state.coulomb_log, rng)
        if rng !== nothing && exact && rank + 1 == layout.rank
            captured[] = deepcopy(rng)
        end
        return state.inner
    end
    function admit_particles(populations, source)
        _pencil_collision_cell_admission(st.inner, populations, source)
        # The unique destination owning the first saved cell counts this entire
        # source file once, even if several destination pencils read its data.
        if _pencil_contains(owned, map(first, source))
            moments = _pencil_collision_repartition_moments(st.inner, populations)
            source_moments[] = map(+, source_moments[], moments)
        end
        return nothing
    end

    inner = remap(st.inner, inner_manifest, location; read_rank, admit_particles)
    _pencil_collision_cell_admission(st.inner, inner.particles, owned)
    validate_roles(st, inner.particles)
    # Distinct name: read_rank's local `rng` must not capture this binding.
    stream = nothing
    if st.rng !== nothing && exact
        stream = captured[]
        stream === nothing && throw(ArgumentError("same-layout restore missed its rank stream"))
    elseif st.rng !== nothing
        stream = _pencil_collision_redistributed_rng(st, manifest, policy.tag)
    end
    delta =
        map(-, _pencil_collision_repartition_moments(st.inner, inner.particles), source_moments[])
    return (
        inner = inner,
        rng = stream,
        collision_epoch = st.collision_seed === nothing ? zero(UInt64) : manifest.collision_epoch,
        source_time = manifest.source_time,
        source_count = manifest.source_count,
        moment_delta = delta,
    )
end

function _pencil_collision_check_repartition_moments(comm, delta, context)
    for local_difference in delta
        difference = _pencil_exact_scalar_sum(
            comm,
            context,
            "repartition moment encoding",
            "repartition moment accumulation",
        ) do
            local_difference
        end
        iszero(difference) || throw(
            ArgumentError(
                "repartition changed saved particle count, charge, momentum or kinetic energy",
            ),
        )
    end
    return nothing
end

function _pencil_collision_checkpoint_common(record, st, expected, ::Type{T}) where {T}
    for name in keys(expected)
        value, reference = getproperty(record, name), getproperty(expected, name)
        typeof(value) === typeof(reference) && isequal(value, reference) ||
            throw(ArgumentError("Pencil collisional PIC checkpoint $name does not match"))
    end
    if st.collision_seed === nothing
        all(
            key -> !haskey(record, key),
            (:collision_epoch, :collision_seed, :collision_order_policy),
        ) || throw(ArgumentError("rank RNG checkpoints cannot contain global collision metadata"))
    else
        record.collision_epoch isa UInt64 ||
            throw(ArgumentError("global collision checkpoint requires a UInt64 epoch"))
        !haskey(record, :rng) ||
            throw(ArgumentError("global collision checkpoints cannot contain a rank RNG"))
    end
    record.initialized === true &&
        record.primed isa Bool &&
        record.last_dt isa T &&
        record.time isa T &&
        record.step isa Int &&
        record.phase === :ready &&
        record.source_time isa T &&
        record.source_count isa Int || throw(
        ArgumentError("Pencil collisional PIC checkpoint requires a typed completed phase/clock"),
    )
    _pencil_collision_checkpoint_field_phase(st, record)
    return _pencil_collision_checkpoint_source_phase(st, record)
end

_pencil_collision_checkpoint_field_phase(st, record) = _pencil_pic_phase_values(
    record.initialized,
    record.primed,
    record.last_dt,
    record.time,
    record.step,
)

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

function _pencil_collision_checkpoint_fixed_clock(st, record)
    (record.step == 0 || isequal(record.last_dt, st.dt)) ||
        throw(ArgumentError("Pencil collisional PIC checkpoint fixed interval differs"))
    if st.collision_seed !== nothing
        replayed = HybridPlasmaPIC._fixed_step_replayed_time(st.dt, record.source_count)
        isequal(replayed, record.source_time) ||
            throw(ArgumentError("global collision checkpoint time differs from its source count"))
    end
    return nothing
end
