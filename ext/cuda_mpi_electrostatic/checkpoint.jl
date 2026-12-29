import SHA

const _DCP_MANIFEST = "cuda-slab-es.manifest"
const _DCP_GENERATION = "cuda-slab-es-"
const _DCP_STATE_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :rank,
    :owned,
    :phase,
    :fields,
    :species,
    :transfer,
    :device_uuid,
)
const _DCP_MANIFEST_KEYS = (:integrator, :schema, :configuration, :phase, :generation, :sha256)
const _DCP_LAYOUT_SCHEMA_OFFSET = 4
const _DCP_BATH_SCHEMA_OFFSET = 4
const _DCP_PAIR_SCHEMA_OFFSET = 8
const _DCP_PHOTO_SCHEMA_OFFSET = 12
const _DCP_FLOAT32_SCHEMA_OFFSET = 16

function _dcp_phase(st)
    phase = (; initialized = st.initialized, time = st.time, step = st.step, last_dt = st.last_dt)
    st.bath === nothing || return merge(phase, (bath = st.bath,))
    st.photo_stock === nothing || return merge(phase, (photoionization = st.pair_supply,))
    return st.pair_supply === nothing ? phase : merge(phase, (pair_supply = st.pair_supply,))
end
_dcp_owned(st) = (st.slab.lower, st.slab.upper)
_dcp_uniform_schema(cfg) = (_dcp_shape(cfg) isa _CH.TSC ? 2 : 0) + (_dcp_is_arbitrary(cfg) ? 2 : 1)
_dcp_layout_schema(cfg) =
    _dcp_uniform_schema(cfg) +
    _DCP_LAYOUT_SCHEMA_OFFSET +
    (cfg.dt isa Float32 ? _DCP_FLOAT32_SCHEMA_OFFSET : 0) +
    (_ces_bath(cfg) === nothing ? 0 : _DCP_BATH_SCHEMA_OFFSET) +
    (_ces_pair_supply(cfg) === nothing ? 0 : _DCP_PAIR_SCHEMA_OFFSET) +
    (_ces_photo_config(cfg) === nothing ? 0 : _DCP_PHOTO_SCHEMA_OFFSET)

_dcp_checkpoint_pair(phase) = get(phase, :photoionization, get(phase, :pair_supply, nothing))

function _dcp_snapshot_locked(st; include_stock = true)
    _dcp_agree(st.comm, "snapshot phase", _dcp_phase(st))
    if _dcp_is_arbitrary(st.configuration)
        _dcp_agree(st.comm, "snapshot global winding receipt", st.winding)
    end
    snapshot = _dcp_gpu(st, "owned snapshot") do
        _dcp_ready(st)
        state = (
            integrator = :cuda_mpi_slab_es_d1,
            schema = _dcp_layout_schema(st.configuration),
            configuration = st.configuration,
            rank = st.rank,
            owned = _dcp_owned(st),
            phase = _dcp_phase(st),
            fields = (rho = Array(st.fields.rho), Ex = Array(st.fields.Ex)),
            species = [_ch_host_particle(ps) for ps in st.species],
            transfer = st.transfer,
            device_uuid = st.device_uuid,
        )
        if _dcp_is_arbitrary(st.configuration)
            state = merge(state, (winding = st.winding,))
        end
        if include_stock && st.photo_stock !== nothing
            state = merge(state, (optical_stock = Array(st.photo_stock.lifetimes),))
        end
        return state
    end
    if include_stock && st.photo_stock !== nothing
        _dcp_photo_verify_clock(st, st.pair_supply, st.time)
    end
    st.bath === nothing || _dcp_bath_check_weight(st, snapshot.species, st.bath)
    return snapshot
end

"""
    cuda_mpi_electrostatic_host_snapshot(st)

Collectively verify the ready phase and copy only this rank's owned arrays to
ordinary host storage. No global particle or field arrays are assembled.
"""
function _CH.cuda_mpi_electrostatic_host_snapshot(st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :snapshot) do
        _dcp_snapshot_locked(st)
    end
end

function _dcp_path(st, dir)
    local_path = _dcp_stage(st, "checkpoint directory name") do
        dir isa AbstractString || throw(ArgumentError("MPI/CUDA slab directory must be a string"))
        abspath(dir)
    end
    return _dcp_agree(st.comm, "checkpoint directory", local_path)
end

_dcp_filename(generation, rank) = joinpath(generation, "rank-$(rank).jls")
_dcp_digest(path) = open(SHA.sha256, path, "r")

function _dcp_checkpoint_phase(p, st)
    keys = (:initialized, :time, :step, :last_dt)
    cfg = st.configuration
    policy = _ces_growth_config(cfg)
    if _ces_photo_config(cfg) !== nothing
        keys = (keys..., :photoionization)
    elseif policy !== nothing
        keys = (keys..., :pair_supply)
    elseif _ces_bath(cfg) !== nothing
        keys = (keys..., :bath)
    end
    _ch_keys(p, keys)
    _cye_phase(p.initialized, p.time, p.step, p.last_dt, st.configuration.dt)
    _ces_bath_phase(st, get(p, :bath, nothing), p.step)
    pair = _dcp_checkpoint_pair(p)
    _dcp_pair_phase(policy, pair, p.time, p.step, cfg.dt)
    if _ces_pair_supply(cfg) !== nothing
        _des_check_pair_history(policy, pair, cfg.dt, p.step)
    end
    return nothing
end

# Schemas 1–4 imply uniform ownership. Schemas 5–8 store the layout, and
# schemas 9–12 bind the layout and the accepted bath epoch and ledger.
# Schemas 13–16 bind the finite rate supply. Schemas 17–20 bind neutral
# photoionization and the represented optical stock in rank shards.
# Schemas 21–36 use the same four layout families at Float32 precision.
# There are no implicit-layout Float32 schemas.
function _dcp_manifest(m, st; repartition = false)
    explicit = m isa NamedTuple && haskey(m, :layout)
    _ch_keys(m, explicit ? (_DCP_MANIFEST_KEYS..., :layout) : _DCP_MANIFEST_KEYS)
    cfg = st.configuration
    m.integrator === :cuda_mpi_slab_es_manifest &&
        (
            explicit || (
                cfg.dt isa Float64 &&
                _ces_bath(cfg) === nothing &&
                _ces_growth_config(cfg) === nothing
            )
        ) &&
        m.schema === (explicit ? _dcp_layout_schema(cfg) : _dcp_uniform_schema(cfg)) &&
        typeof(m.configuration) === typeof(cfg) ||
        throw(ArgumentError("MPI/CUDA slab checkpoint schema or configuration type differs"))
    saved_ranks = m.configuration.ranks
    expected = repartition ? merge(cfg, (ranks = saved_ranks,)) : cfg
    n = only(cfg.n)
    2 <= saved_ranks <= n && isequal(m.configuration, expected) ||
        throw(ArgumentError("MPI/CUDA slab requires its exact saved rank count and configuration"))
    width = _dcp_minimum_slab_width(_dcp_shape(cfg))
    saved_layout = explicit ? m.layout : _dcp_uniform_layout(n, saved_ranks)
    _dcp_check_layout(saved_layout, n, saved_ranks, width)
    _dcp_check_layout(st.layout, n, st.size, width)
    _dcp_checkpoint_phase(m.phase, st)
    m.generation isa String &&
        startswith(m.generation, _DCP_GENERATION) &&
        basename(m.generation) == m.generation &&
        !occursin('\\', m.generation) ||
        throw(ArgumentError("invalid MPI/CUDA slab checkpoint generation name"))
    m.sha256 isa Vector{UInt8} && length(m.sha256) == 32 * saved_ranks ||
        throw(ArgumentError("invalid MPI/CUDA slab checksum inventory"))
    return saved_layout
end

function _dcp_shard(s, st, phase)
    schema = _dcp_layout_schema(st.configuration)
    return _dcp_shard(s, st.configuration, st.rank, _dcp_owned(st), phase, schema)
end

function _dcp_shard(s, cfg, rank, owned, phase, schema)
    T = typeof(cfg.dt)
    arbitrary = _dcp_is_arbitrary(cfg)
    photo = _ces_photo_config(cfg)
    shard_keys = arbitrary ? (_DCP_STATE_KEYS..., :winding) : _DCP_STATE_KEYS
    _ch_keys(s, photo === nothing ? shard_keys : (shard_keys..., :optical_stock))
    s.integrator === :cuda_mpi_slab_es_d1 &&
        s.schema === schema &&
        typeof(s.configuration) === typeof(cfg) &&
        isequal(s.configuration, cfg) &&
        isequal(s.rank, rank) &&
        isequal(s.owned, owned) &&
        typeof(s.phase) === typeof(phase) &&
        isequal(s.phase, phase) ||
        throw(ArgumentError("MPI/CUDA slab rank snapshot policy, ownership or phase differs"))
    s.transfer isa NTuple{2,Int} &&
        all(>=(0), s.transfer) &&
        (!iszero(phase.step) || s.transfer == (0, 0)) ||
        throw(ArgumentError("invalid MPI/CUDA slab migration receipt"))
    if arbitrary
        s.winding isa NTuple{2,Float64} &&
            all(_ch_supported, s.winding) &&
            (!iszero(phase.step) || all(iszero, s.winding)) ||
            throw(ArgumentError("invalid MPI/CUDA slab winding receipt"))
    end
    s.device_uuid isa String && !isempty(s.device_uuid) ||
        throw(ArgumentError("invalid MPI/CUDA slab device provenance"))
    _ch_keys(s.fields, (:rho, :Ex))
    arrays = AbstractArray[]
    for a in values(s.fields)
        _ch_host_vector(a, T, owned[2] - owned[1] + 1)
        push!(arrays, a)
    end
    _ch_host_supported(values(s.fields))
    s.species isa Vector && length(s.species) == length(cfg.species) ||
        throw(ArgumentError("MPI/CUDA slab snapshot populations differ"))
    for (i, p) in enumerate(s.species)
        _ch_keys(p, _CH_PARTICLE_KEYS)
        p.q isa T && p.m isa T && isequal((p.q, p.m), cfg.species[i]) ||
            throw(ArgumentError("MPI/CUDA slab saved original particle factors differ"))
        p.x isa Tuple{Vector{T}} && p.v isa NTuple{3,Vector{T}} && p.weight isa Vector{T} ||
            throw(ArgumentError("MPI/CUDA slab requires ordinary host particle vectors"))
        count = length(p.weight)
        0 <= count <= _DCP_LIMIT ||
            throw(ArgumentError("MPI/CUDA slab saved particle count exceeds capacity"))
        physical = (p.x..., p.v..., p.weight)
        foreach(a -> _ch_host_vector(a, T, count), physical)
        _ch_host_vector(p.id, UInt64, count)
        _ch_host_vector(p.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < only(cfg.L), only(p.x)) && all(>=(0), p.weight) ||
            throw(ArgumentError("MPI/CUDA slab saved positions or weights are invalid"))
        append!(arrays, (physical..., p.id, p.tag))
    end
    pair = _dcp_checkpoint_pair(phase)
    pair === nothing || _dcp_pair_host_counts(s.species, _ces_growth_config(cfg), pair)
    photo === nothing || _dcp_photo_check_shard(s.optical_stock, photo, rank, cfg.ranks)
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("MPI/CUDA slab snapshot physical arrays must be independent"))
    end
    return nothing
end

function _dcp_replay_births(st, particles, pair, latest)
    iszero(pair.last_born) && return nothing
    cfg = st.configuration
    photo = _ces_photo_config(cfg)
    photo === nothing && return _dcp_pair_replay(st, particles, pair)
    for (s, ps) in enumerate(particles)
        _ch_launch!(
            st,
            "latest committed reaction product replay",
            _dcp_photo_birth_replay!,
            length(ps.id),
            _cx_binding(ps),
            _ch_device_vector(latest[s]),
            pair.initial_max_id,
            photo.capacity,
            s,
            _ces_photo_key(photo),
            only(cfg.L),
            photo.weight,
            photo.speeds,
            photo.tag,
        )
    end
    return nothing
end

# A checksum can seal a modified product just as easily as a valid one.
# Enforce the reader's birth replay before creating a checkpoint generation.
function _dcp_verify_source_write(st, state)
    pair = _dcp_checkpoint_pair(state.phase)
    pair === nothing && return nothing
    latest = nothing
    if st.photo_stock !== nothing
        # The ready check replayed native depths before the snapshot.
        _dcp_photo_history(st, state.phase, state.optical_stock)
        if pair.last_born > 0
            latest =
                _dcp_photo_issued(st, state.species, pair, state.optical_stock, state.phase.time)
        end
    end
    if pair.last_born > 0
        _dcp_gpu(st, "checkpoint birth replay") do
            _dcp_replay_births(st, st.species, pair, latest)
        end
    end
    return nothing
end

"""
    save_mpi_checkpoint(dir, st::CUDAMPIElectrostaticStepper)

Write each rank's owned state to a fresh generation in a shared directory.
After all rank files are complete, atomically publish the common manifest
with their checksums. Prior generations remain available to existing readers.
"""
function _CH.save_mpi_checkpoint(dir, st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :checkpoint_save) do
        base = _dcp_path(st, dir)
        state = _dcp_snapshot_locked(st)
        _dcp_stage(st, "owned checkpoint state") do
            _dcp_checkpoint_phase(state.phase, st)
            _dcp_shard(state, st, state.phase)
        end
        _dcp_verify_source_write(st, state)
        manifest_path = joinpath(base, _DCP_MANIFEST)
        generation = _dcp_stage(st, "checkpoint generation") do
            if st.rank == 0
                mkpath(base)
                if ispath(manifest_path)
                    _dcp_manifest(Serialization.deserialize(manifest_path), st)
                end
                basename(mktempdir(base; prefix = _DCP_GENERATION, cleanup = false))
            else
                ""
            end
        end
        generation = _DCPMPI.bcast(generation, 0, st.comm)
        digest = _dcp_stage(st, "owned shard publication") do
            filename = _dcp_filename(joinpath(base, generation), st.rank)
            _CH._atomic_serialize(filename, state)
            _dcp_digest(filename)
        end
        checksums = _DCPMPI.Allgather(digest, st.comm)
        _dcp_stage(st, "checkpoint manifest publication") do
            if st.rank == 0
                manifest = (
                    integrator = :cuda_mpi_slab_es_manifest,
                    schema = _dcp_layout_schema(st.configuration),
                    configuration = st.configuration,
                    phase = state.phase,
                    generation = generation,
                    sha256 = checksums,
                    layout = copy(st.layout),
                )
                _dcp_manifest(manifest, st)
                _CH._atomic_serialize(manifest_path, manifest)
            end
        end
        manifest_path
    end
end

# Publish owned replacements on `layout`. A changed layout allocates its
# slab-sized candidate, halo, scratch and device owner table before commit.
function _dcp_restore!(st, state, phase, layout = st.layout; admitted_ids = false)
    bath = get(phase, :bath, nothing)
    pair = _dcp_checkpoint_pair(phase)
    pair === nothing || _dcp_pair_checkpoint_global(st, state.species, pair; admitted_ids)
    photo = _ces_photo_config(st.configuration)
    latest = if photo !== nothing
        _dcp_gpu(st, "live optical stock binding") do
            _dcp_storage(st)
            admitted_ids || _dcp_photo_native_stock(st)
        end
        _dcp_photo_verify_clock(st, pair, phase.time)
        if admitted_ids
            nothing
        else
            records = state.optical_stock
            _dcp_gpu(st, "saved optical shard replay") do
                _dcp_photo_check_shard(records, photo, st.rank, st.size)
                _ch_launch!(
                    st,
                    "native optical stock replay",
                    _ces_photo_check_lifetimes!,
                    length(records),
                    st.photo_stock.lifetimes,
                    _ch_device_vector(records),
                )
            end
            _dcp_photo_history(st, phase, records)
            _dcp_photo_issued(st, state.species, pair, records, phase.time)
        end
    else
        nothing
    end
    if bath !== nothing && !admitted_ids
        _dcp_bath_require_ids(st.comm, (ps.id for ps in state.species))
        _dcp_bath_check_weight(st, state.species, bath)
    end
    prepared = _dcp_gpu(st, "resident checkpoint replacements") do
        _dcp_storage(st)
        cfg = st.configuration
        shape = _dcp_shape(cfg)
        _dcp_check_layout(layout, only(cfg.n), st.size, _dcp_minimum_slab_width(shape))
        slab = _dcp_slab(layout, st.rank, st.size)
        count = _dcp_count(slab)
        length(state.fields.rho) == length(state.fields.Ex) == count || throw(
            DimensionMismatch("MPI/CUDA slab restored fields differ from the owned slab width"),
        )
        T = typeof(cfg.dt)
        fields =
            _DCPFields(_ch_device_vector(state.fields.rho), _ch_device_vector(state.fields.Ex))
        particles = _cye_restore_particles(T, state.species)
        _dcp_validate_particles(st, particles, slab)
        bath_rows =
            bath === nothing ? nothing : _dcp_bath_bind(particles, st.bath_rows, _ces_bath(cfg))
        pair_rows = if pair === nothing
            nothing
        else
            if photo === nothing || latest !== nothing
                _dcp_replay_births(st, particles, pair, latest)
            end
            _dcp_bath_bind(particles, st.pair_rows, nothing)
        end
        _ch_launch!(st, "restored slab fields", _ch_vector_values!, count, _ces_arrays(fields))
        binding = [_cx_binding(ps) for ps in particles]
        arbitrary = _dcp_is_arbitrary(cfg)
        motion = [_dcp_motion(length(ps.weight), arbitrary, T) for ps in particles]
        recycled = _dcp_recycle(st.species)
        geometry, candidate = if layout == st.layout
            (_dcp_geometry(st), st.fields)
        else
            adopted = copy(layout)
            replacement = (
                slab = slab,
                layout = adopted,
                owners = _ch_device_vector(adopted),
                charge_halo = _cx_array(T, (count + _dcp_charge_halo_width(shape),)),
                scratch = _cx_array(T, (count,)),
            )
            (replacement, _dcp_fields(T, count))
        end
        (fields, candidate, geometry, particles, binding, motion, recycled, bath_rows, pair_rows)
    end
    fields, candidate, geometry, particles, binding, motion, recycled, bath_rows, pair_rows =
        prepared
    return _dcp_commit!(
        st,
        particles,
        fields,
        candidate,
        geometry,
        binding,
        recycled,
        motion,
        phase.time,
        phase.step,
        phase.last_dt,
        state.transfer,
        get(state, :winding, nothing),
        bath,
        bath_rows,
        pair,
        pair_rows,
    )
end

function _dcp_read_shard(base, manifest, rank, owned)
    filename = _dcp_filename(joinpath(base, manifest.generation), rank)
    begin_index = 32 * rank + 1
    expected = view(manifest.sha256, begin_index:begin_index+31)
    saved = open(filename, "r") do io
        SHA.sha256(io) == expected ||
            throw(ArgumentError("MPI/CUDA slab rank checkpoint checksum differs"))
        seekstart(io)
        Serialization.deserialize(io)
    end
    _dcp_shard(saved, manifest.configuration, rank, owned, manifest.phase, manifest.schema)
    return saved
end

"""
    load_mpi_checkpoint!(st::CUDAMPIElectrostaticStepper, dir; repartition=false)

Verify all saved rank checksums and ownership against the saved slab layout.
By default the same rank count is required and the target adopts the saved
layout, including a nonuniform layout written after
`cuda_mpi_electrostatic_rebalance!`. Set `repartition=true` to redistribute
the stored fields and particles onto the target's current layout, which may
use a different rank count on the same grid. Every rank must admit its
replacements before the saved fields and clock are published.
"""
function _CH.load_mpi_checkpoint!(st::_ResidentCUDAMPIES, dir; repartition = false)
    return _dcp_operation(st, :checkpoint_restore) do
        base = _dcp_path(st, dir)
        policy = _dcp_stage(st, "checkpoint repartition policy") do
            repartition isa Bool || throw(ArgumentError("checkpoint repartition must be a Bool"))
            repartition
        end
        _dcp_agree(st.comm, "checkpoint repartition policy", policy)
        manifest = _dcp_stage(st, "checkpoint manifest read") do
            st.rank == 0 ? Serialization.deserialize(joinpath(base, _DCP_MANIFEST)) : nothing
        end
        manifest = _DCPMPI.bcast(manifest, 0, st.comm)
        saved_layout = _dcp_stage(st, "checkpoint manifest validation") do
            _dcp_manifest(manifest, st; repartition = policy)
        end
        _dcp_agree(st.comm, "checkpoint target layout", st.layout)
        if manifest.configuration.ranks != st.size || (policy && saved_layout != st.layout)
            return _dcp_restore_remapped!(st, base, manifest, saved_layout)
        end
        state = _dcp_stage(st, "checksum and rank ownership validation") do
            _dcp_read_shard(base, manifest, st.rank, _dcp_layout_bounds(saved_layout, st.rank))
        end
        if _dcp_is_arbitrary(st.configuration)
            _dcp_agree(st.comm, "restored global winding receipt", state.winding)
        end
        _dcp_restore!(st, state, manifest.phase, saved_layout)
    end
end

include("repartition.jl")
include("rebalance.jl")

# Only the physical record crosses MPI. Direct routing downloads one extra
# destination word per departure for host-side ordering. Count sends once,
# as in the rebalance receipt, and count uploads at the receiving device.
function _dcp_particle_staging(cfg, transfer)
    sent, received = map(BigInt, transfer)
    words = _dcp_words(typeof(get(cfg, :dt, 0.0)))
    packed_words = words + Int(_dcp_is_arbitrary(cfg))
    return (
        download = packed_words * sizeof(UInt64) * sent,
        exchange = words * sizeof(UInt64) * sent,
        upload = words * sizeof(UInt64) * received,
    )
end

"""
    cuda_mpi_electrostatic_diagnostics(st)

Compute collective scalar charge, energy and projected Gauss diagnostics from
an explicit rank-local snapshot. No full rank-owned fields are gathered.
`last_local_particle_host_staging` reports downloaded, MPI-sent and uploaded
migration packet bytes, excluding control, halo, source and observation data.
"""
function _CH.cuda_mpi_electrostatic_diagnostics(st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :diagnostics) do
        s = _dcp_snapshot_locked(st; include_stock = false)
        local_mean, electric_mean, kinetic, field, counts = _dcp_stage(st, "local diagnostics") do
            Q = _CH._exact_rational
            n, dx = only(st.configuration.n), Q(only(st.configuration.dx))
            T = typeof(st.configuration.dt)
            particles = _CH.ParticleSet{1,T}[
                _CH.ParticleSet{1,T}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m) for p in s.species
            ]
            native(x, name) = _dcp_native(_CH._from_exact(Float64, x), name)
            return (
                native(_CH._exact_float_sum(s.fields.rho) / n, "diagnostic charge mean"),
                native(_CH._exact_float_sum(s.fields.Ex) / n, "diagnostic electric mean"),
                native(_CH._kinetic_energy_rational(particles), "diagnostic kinetic energy"),
                native(
                    dx * _CH._field_square_sum_exact((s.fields.Ex,)) / 2,
                    "diagnostic field energy",
                ),
                Int64[length(p.weight) for p in particles],
            )
        end
        values = _DCPMPI.Allreduce(Float64[local_mean, electric_mean, kinetic, field], +, st.comm)
        total_counts = _DCPMPI.Allreduce(counts, +, st.comm)
        incoming = [zero(eltype(s.fields.Ex))]
        _dcp_sendrecv!(st, [last(s.fields.Ex)], incoming, st.slab.right, st.slab.left, 41)
        local_gauss = _dcp_stage(st, "periodic Gauss diagnostic") do
            all(isfinite, values) ||
                throw(ArgumentError("MPI/CUDA slab diagnostic global reduction is nonfinite"))
            Q = _CH._exact_rational
            dx, mean = Q(only(st.configuration.dx)), Q(values[1])
            left = Q(only(incoming))
            result = zero(Rational{BigInt})
            for (rho, field) in zip(s.fields.rho, s.fields.Ex)
                right = Q(field)
                result = max(result, abs((right - left) / dx - Q(rho) + mean))
                left = right
            end
            _dcp_native(_CH._from_exact(Float64, result), "diagnostic Gauss residual")
        end
        gauss = _DCPMPI.Allreduce(local_gauss, max, st.comm)
        staging = _dcp_particle_staging(st.configuration, st.transfer)
        result = (
            rank = st.rank,
            owned = _dcp_owned(st),
            layout = Tuple(st.layout),
            time = st.time,
            step = st.step,
            global_counts = total_counts,
            projected_mean_charge = values[1],
            electric_mean = values[2],
            kinetic_energy = values[3],
            electric_energy = values[4],
            projected_gauss_error = gauss,
            last_local_migrants_sent = st.transfer[1],
            last_local_migrants_received = st.transfer[2],
            last_local_particle_payload_bytes = (staging.exchange, staging.upload),
        )
        if st.bath !== nothing
            result = merge(result, (velocity_bath = st.bath,))
        end
        if st.photo_stock !== nothing
            result = merge(result, (photoionization = _dcp_photo_diagnostics(st, s.species),))
        elseif st.pair_supply !== nothing
            pair = st.pair_supply
            policy = _ces_pair_supply(st.configuration)
            result = merge(
                result,
                (
                    pair_supply = merge(
                        pair,
                        (
                            remaining = policy.capacity - pair.born,
                            last_transfer = _ces_pair_transfer(policy, s.species, pair.last_born),
                            total_transfer = _ces_pair_transfer(policy, s.species, pair.born),
                        ),
                    ),
                ),
            )
        end
        if _dcp_is_arbitrary(st.configuration)
            result = merge(
                result,
                (last_winding_charge = s.winding[1], last_mean_current_impulse = s.winding[2]),
            )
        end
        return merge(result, (last_local_particle_host_staging = staging,))
    end
end
