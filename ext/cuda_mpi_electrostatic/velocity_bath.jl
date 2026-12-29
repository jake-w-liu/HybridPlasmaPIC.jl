const _DCP_BATH_FAMILY = 0x44435045534f5531 # DCPESOU1

struct _DCPBathRows
    accepted_id::_CHI
    candidate_id::_CHI
    transfer::Union{Nothing,_CESBathBuffer}
end

_dcp_bath_arrays(w::_DCPBathRows) =
    w.transfer === nothing ? (w.accepted_id, w.candidate_id) :
    (w.accepted_id, w.candidate_id, w.transfer)

function _dcp_bath_configuration(settings, dt, species)
    configured = _ces_bath_configuration(settings, dt, species)
    configured === nothing && return nothing
    return merge(
        configured,
        (
            policy = :homogeneous_ornstein_uhlenbeck_philox_particle_id_v1,
            work_policy = :scaled_local_fixed_tree_exact_rank_sum_v1,
        ),
    )
end

# Global identity is admitted when IDs are already on host, at construction
# and after checkpoint assembly. Every ID, even a zero-weight marker's, is
# sent to one deterministic validator; no observer needs all particles.
function _dcp_bath_require_ids(comm, ids; source = "velocity bath")
    ranks = Int(_DCPMPI.Comm_size(comm))
    counts, offsets, send = _dcp_stage(comm, "$source global ID buckets") do
        buckets = [UInt64[] for _ = 1:ranks]
        for population in ids, id in population
            iszero(id) && throw(ArgumentError("MPI/CUDA $source requires positive particle IDs"))
            owner = Int(mod(_CH._mix64(id), UInt64(ranks))) + 1
            push!(buckets[owner], id)
        end
        sizes = [_CH._check_mpi_count(length(b), "$source ID bucket size") for b in buckets]
        offsets, total = _CH._mpi_byte_displacements(sizes)
        joined = Vector{UInt64}(undef, total)
        for (bucket, offset) in zip(buckets, offsets)
            isempty(bucket) || copyto!(joined, Int(offset) + 1, bucket, 1, length(bucket))
        end
        sizes, offsets, joined
    end
    received = _DCPMPI.Alltoall(_DCPMPI.UBuffer(counts, 1), comm)
    recv_offsets, receive = _dcp_stage(comm, "$source ID validation receive allocation") do
        displacements, total = _CH._mpi_byte_displacements(received)
        displacements, Vector{UInt64}(undef, total)
    end
    _DCPMPI.Alltoallv!(
        _DCPMPI.VBuffer(send, counts, offsets),
        _DCPMPI.VBuffer(receive, received, recv_offsets),
        comm,
    )
    return _dcp_stage(comm, "$source ID uniqueness") do
        sort!(receive)
        all(p -> receive[p-1] != receive[p], 2:length(receive)) ||
            throw(ArgumentError("MPI/CUDA $source requires globally unique particle IDs"))
        nothing
    end
end

# The bath preserves all weights, even across migration. The phase has
# already been agreed across ranks, but an active marker can live anywhere.
function _dcp_bath_check_weight(st, species, phase)
    isequal(phase, _ces_zero_bath(phase.epoch)) && return nothing
    active = _dcp_stage(st, "velocity bath active weights") do
        coefficients = _ces_bath(st.configuration).coefficients
        any(eachindex(species)) do s
            !_ces_bath_identity(coefficients[s]) && any(>(0), species[s].weight)
        end
    end
    _DCPMPI.Allreduce(Int(active), max, st.comm) == 1 ||
        throw(ArgumentError("MPI/CUDA velocity bath without active weight has a transfer"))
    return nothing
end

function _dcp_bath_bind(species, previous, settings)
    return map(eachindex(species)) do s
        ps = species[s]
        n = length(ps.id)
        old = previous === nothing ? nothing : previous[s]
        rows = if old !== nothing && length(old.accepted_id) == n
            # A failed proposal may dirty only the uncommitted witness.
            _DCPBathRows(old.candidate_id, old.accepted_id, old.transfer)
        else
            transfer = _ces_bath_active(settings, s) ? _CESBathBuffer(undef, n) : nothing
            _DCPBathRows(_CHI(undef, n), _CHI(undef, n), transfer)
        end
        copyto!(rows.accepted_id, ps.id)
        rows
    end
end

function _dcp_bath_id_values!(status, ids, accepted, count)
    p = _ch_index()
    if p <= count
        @inbounds valid = ids[p] == accepted[p]
        valid || _ch_flag!(status, 4, p, 0)
    end
    return nothing
end

function _dcp_bath_kick!(
    status,
    v,
    ids,
    weight,
    mass,
    attenuation,
    noise,
    key,
    prefix,
    step,
    transfer,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            if _ch_zero(weight[p])
                transfer[p] = (0.0, 0.0, 0.0, 0.0)
                return nothing
            end
            id = ids[p]
            # The counter words are (species<<16 | block, id_low, id_high, step).
            # The epoch is a bijective part of the key for fixed seed and family.
            stream =
                _CH._CounterCellStream(key, id % UInt32, UInt32(id >> 32), step, prefix, 0x0000ffff)
            cursor = _CH._counter_cursor()
            before = (v[1][p], v[2][p], v[3][p])
            v1, ok1, cursor = _ces_bath_axis(Float64(before[1]), stream, cursor, attenuation, noise)
            v2, ok2, cursor = _ces_bath_axis(Float64(before[2]), stream, cursor, attenuation, noise)
            v3, ok3, cursor = _ces_bath_axis(Float64(before[3]), stream, cursor, attenuation, noise)
            if cursor.exhausted || !(ok1 && ok2 && ok3)
                _ch_flag!(status, 4, p, 0)
                return nothing
            end
            # Charge work and momentum for the endpoint actually published.
            rounded = map(x -> _cye_store(x, eltype(weight)), (v1, v2, v3))
            if !all(last, rounded)
                _ch_flag!(status, 4, p, 0)
                return nothing
            end
            after = map(first, rounded)
            delta = _ces_bath_particle_transfer(
                map(Float64, before),
                map(Float64, after),
                Float64(mass),
                Float64(weight[p]),
            )
            if !all(isfinite, delta)
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            v[1][p], v[2][p], v[3][p] = after
            transfer[p] = delta
        end
    end
    return nothing
end

_dcp_bath_candidate(st, particles, ::Nothing) = (nothing, nothing)

function _dcp_bath_candidate(st, particles, step::UInt32)
    settings = _ces_bath(st.configuration)
    old = st.bath
    local_delta, rows = _dcp_gpu(st, "resident velocity bath candidate") do
        prepared = _dcp_bath_bind(particles, st.bath_rows, settings)
        key = _CH._counter_cell_key(settings.seed, _DCP_BATH_FAMILY, old.epoch)
        receipt = Vector{_CESBathTransfer}(undef, 1)
        delta = (0.0, 0.0, 0.0, 0.0)
        for (s, ps) in enumerate(particles)
            count = length(ps.id)
            (_ces_bath_active(settings, s) && count > 0) || continue
            (; attenuation, noise) = settings.coefficients[s]
            transfer = prepared[s].transfer::_CESBathBuffer
            _ch_launch!(
                st,
                "MPI/CUDA electrostatic velocity bath",
                _dcp_bath_kick!,
                count,
                ps.v,
                prepared[s].accepted_id,
                ps.weight,
                ps.m,
                attenuation,
                noise,
                key,
                UInt32(s) << 16,
                step,
                transfer,
            )
            delta = map(+, delta, _ces_bath_sum!(st, transfer, receipt))
        end
        all(isfinite, delta) ||
            throw(ArgumentError("MPI/CUDA velocity bath local ledger overflow"))
        delta, prepared
    end
    gathered = _DCPMPI.Allgather(collect(local_delta), st.comm)
    bath = _dcp_stage(st, "global velocity bath ledger") do
        values = ntuple(4) do c
            exact = _CH._exact_float_sum(view(gathered, c:4:length(gathered)))
            _CH._from_exact(Float64, exact)
        end
        last_work, last_momentum = first(values), Base.tail(values)
        previous_work, previous_momentum = old.total_work, old.total_momentum
        total_work = previous_work + last_work
        total_momentum = map(+, previous_momentum, last_momentum)
        phase = (;
            epoch = old.epoch,
            previous_work,
            last_work,
            total_work,
            previous_momentum,
            last_momentum,
            total_momentum,
        )
        _ces_bath_phase(st, phase, Int(step))
        return phase
    end
    return bath, rows
end
