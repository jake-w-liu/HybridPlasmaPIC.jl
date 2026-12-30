# Particles belong to contiguous x slabs. The Maxwell field is replicated.
# Sparse exact current contributions follow the *opening* particle owners,
# including pieces outside their slab. Endpoints migrate before the final kick.
mutable struct DistributedMaterialYeePIC{D,T,C} <: AbstractIntegrator
    const comm::MPI.Comm
    const rank::Int
    const ranks::Int
    const configuration::C
    const order::Vector{Dict{UInt64,Int}}
    frame::_MYFrame{D,T}
    receipt::Union{Nothing,_MYReceipt{D,T},_MYCollisionReceipt{D,T}}
    const busy::Threads.Atomic{Bool}

    function DistributedMaterialYeePIC(
        comm::MPI.Comm,
        rank::Int,
        ranks::Int,
        configuration::C,
        order::Vector{Dict{UInt64,Int}},
        frame::_MYFrame{D,T},
        receipt::Union{Nothing,_MYReceipt{D,T},_MYCollisionReceipt{D,T}},
        busy::Threads.Atomic{Bool},
    ) where {D,T,C}
        return new{D,T,C}(comm, rank, ranks, configuration, order, frame, receipt, busy)
    end
end

const _MYMPI = "distributed material Yee"
_mym_stage(f, comm, label) = _mpi_collective_stage(f, comm, _MYMPI, label)
maxwell_cfl(st::DistributedMaterialYeePIC) = st.configuration.cfl

# Both collective solvers load the serial payload on rank zero. The path
# passed through a collective can lose its inferred type. Keep the reader
# restricted to file paths even in that case.
_mpi_serial_payload(path::AbstractString, archive::Bool) =
    archive ? load_run(path).state : deserialize(path)

# Three exchanges of records, shared with the solid torus. `context` starts their messages.
# Here rank zero computes a record for all ranks.
function _mpi_root_record(f, comm, context)
    bytes = _mpi_collective_stage(comm, context, "root encoding") do
        MPI.Comm_rank(comm) == 0 || return UInt8[]
        encoded = _serialize_mpi_payload(f())
        _check_mpi_byte_count(length(encoded))
        encoded
    end
    n = MPI.Allreduce(length(bytes), max, comm)
    _mpi_collective_stage(comm, context, "broadcast storage") do
        resize!(bytes, n)
    end
    MPI.Bcast!(bytes, 0, comm)
    return _mpi_collective_stage(comm, context, "broadcast decode") do
        _deserialize_mpi_payload(NamedTuple, bytes)
    end
end

# Every rank must hold the record of rank zero.
function _mpi_same_record(comm, context, record)
    reference = _mpi_root_record(() -> record, comm, context)
    _mpi_collective_stage(comm, context, "configuration agreement") do
        isequal(record, reference) || throw(ArgumentError("$context rank settings differ"))
    end
    return nothing
end

# Every rank computes a record, and each rank receives all of them.
function _mpi_all_records(f, comm, context)
    encoded = _mpi_collective_stage(comm, context, "contribution encoding") do
        bytes = _serialize_mpi_payload(f())
        _check_mpi_byte_count(length(bytes))
        bytes
    end
    counts = MPI.Allgather(Cint(length(encoded)), comm)
    offsets, buffer = _mpi_collective_stage(comm, context, "contribution storage") do
        offsets, total = _mpi_byte_displacements(counts)
        offsets, Vector{UInt8}(undef, total)
    end
    MPI.Allgatherv!(encoded, MPI.VBuffer(buffer, counts, offsets), comm)
    return _mpi_collective_stage(comm, context, "contribution decode") do
        map(counts, offsets) do n, offset
            chunk = view(buffer, (Int(offset)+1):(Int(offset)+Int(n)))
            _deserialize_mpi_payload(NamedTuple, chunk)
        end
    end
end

function _mym_lock(f, st, operation)
    acquired = Threads.atomic_cas!(st.busy, false, true) == false
    try
        _mym_stage(st.comm, "phase preflight") do
            acquired || throw(ArgumentError("$_MYMPI already has an active operation"))
            _mixed_mode(typeof(st.frame.time))
        end
        (; step, time) = st.frame
        _mpi_same_record(st.comm, _MYMPI, (; operation, step, time))
        return f()
    finally
        acquired && Threads.atomic_xchg!(st.busy, false)
    end
end

function _mym_order(cfg)
    order = [Dict{UInt64,Int}(id => i for (i, id) in enumerate(p.id)) for p in cfg.initial]
    for b in cfg.births
        table = order[b.population]
        table[b.id] = Base.checked_add(length(table), 1)
    end
    return order
end

@inline function _mym_owner(cfg, ranks, x)
    cell = min(cfg.g.n[1] - 1, floor(Int, _exact_rational(x) / cfg.dx[1]))
    return Int(fld(Base.widemul(cell, ranks), cfg.g.n[1]))
end

function _mym_rows(ps::ParticleSet{D,T}, indices) where {D,T}
    return ParticleSet{D,T}(
        map(a -> a[indices], ps.x),
        map(a -> a[indices], ps.v),
        ps.weight[indices],
        ps.id[indices],
        ps.tag[indices],
        ps.q,
        ps.m,
    )
end

function _mym_frame(f, species)
    return _MYFrame(f.fields, species, f.charge, f.surface, f.totals, f.issued, f.time, f.step)
end

function _mym_split(cfg, f, rank, ranks)
    species = map(f.species) do p
        keep = findall(x -> _mym_owner(cfg, ranks, x) == rank, p.x[1])
        _mym_rows(p, keep)
    end
    return _mym_frame(f, species)
end

_mym_receipt(r, opening) =
    _my_receipt(opening, r.steps, r.dt, r.events, r.current, r.work, _my_transfers(r))

function _mym_partition(model, saved, rank, ranks)
    frame, r = _validate_checkpoint_state(saved, model)
    cfg = model.configuration
    current = _mym_split(cfg, frame, rank, ranks)
    previous = r === nothing ? nothing : _mym_receipt(r, _mym_split(cfg, r.opening, rank, ranks))
    return current, previous
end

"""
    distributed_material_yee_pic(model::MaterialYeePIC; comm=MPI.COMM_WORLD)

Collectively start an x-slab particle decomposition. Rank zero provides the
opening synchronized state. All ranks supply compatible serial configurations.
Each rank owns its particles and a complete copy of the Maxwell field.
"""
function distributed_material_yee_pic(model::MaterialYeePIC; comm::MPI.Comm = MPI.COMM_WORLD)
    ensure_mpi_initialized!()
    rank, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    saved = _mpi_root_record(comm, _MYMPI) do
        _my_operation(() -> _my_payload(model), model)
    end
    return _mym_stage(comm, "initial ownership") do
        cfg = saved.configuration
        ranks <= cfg.g.n[1] || throw(ArgumentError("$_MYMPI needs at least one x cell per rank"))
        frame, receipt = _mym_partition(model, saved, rank, ranks)
        DistributedMaterialYeePIC(
            comm,
            rank,
            ranks,
            cfg,
            _mym_order(cfg),
            frame,
            receipt,
            Threads.Atomic{Bool}(false),
        )
    end
end

# Join the particles of all packets in the order of the whole inventory.
function _mym_merge(st::DistributedMaterialYeePIC{D,T}, packets) where {D,T}
    return map(enumerate(st.configuration.initial)) do (s, initial)
        ps = ParticleSet{D,T}(0; q = initial.q, m = initial.m)
        for packet in packets
            p = packet[s]
            foreach(append!, ps.x, p.x)
            foreach(append!, ps.v, p.v)
            append!(ps.id, p.id)
            append!(ps.tag, p.tag)
            append!(ps.weight, p.weight)
        end
        _mym_rows(ps, sortperm(ps.id; by = id -> st.order[s][id]))
    end
end

function _mym_migrate(st, species)
    outgoing = _mym_stage(st.comm, "particle routing") do
        routes = [[Int[] for _ = 1:st.ranks] for _ in species]
        for (s, ps) in enumerate(species), i in eachindex(ps.weight)
            rank = _mym_owner(st.configuration, st.ranks, ps.x[1][i])
            push!(routes[s][rank+1], i)
        end
        map(1:st.ranks) do r
            all(isempty(rows[r]) for rows in routes) && return UInt8[]
            packet = [_mym_rows(ps, routes[s][r]) for (s, ps) in enumerate(species)]
            _serialize_mpi_payload(packet)
        end
    end
    incoming = _mpi_alltoallv_bytes(outgoing, st.comm)
    return _mym_stage(st.comm, "particle assembly") do
        packets = [
            _deserialize_mpi_payload(typeof(species), chunk) for
            chunk in incoming if !isempty(chunk)
        ]
        _mym_merge(st, packets)
    end
end

_mym_sparse(a) = Pair{Int,_CompositeQ}[i => a[i] for i = 1:length(a) if !iszero(a[i])]

function _mym_add!(dest, entries)
    for (i, value) in entries
        dest[i] += value
    end
    return nothing
end

function _mym_interval(st::DistributedMaterialYeePIC{D}, before, workspace) where {D}
    cfg, comm = st.configuration, st.comm
    proposal = _mym_stage(comm, "opening wall and trajectory update") do
        time, step = _validated_step_clock(before.time, before.step, cfg.dt)
        ps = deepcopy(before.species)
        events = _MYEvent{D}[]
        surface = _my_charge_grid(cfg.g)
        current = _my_current(before.fields)
        owns = position -> _mym_owner(cfg, st.ranks, position[1]) == st.rank
        issued = _my_inject!(cfg, ps, events, surface, step, before.issued, owns)
        _my_drift!(cfg, step, ps, before.fields, current, surface, events)
        (; time, step, ps, events, issued, surface, current)
    end
    migrated = _mym_migrate(st, proposal.ps)
    packets = _mpi_all_records(comm, _MYMPI) do
        charge = _my_charge(cfg, migrated)
        charge .-= cfg.fixed
        (;
            charge = _mym_sparse(charge),
            surface = _mym_sparse(proposal.surface),
            current = map(_mym_sparse, proposal.current),
            events = proposal.events,
        )
    end
    return _mym_stage(comm, "replicated field and owned endpoint") do
        events = _MYEvent{D}[]
        current = _my_current(before.fields)
        charge, surface = copy(cfg.fixed), copy(before.surface)
        for packet in packets
            _mym_add!(charge, packet.charge)
            _mym_add!(surface, packet.surface)
            foreach(_mym_add!, current, packet.current)
            append!(events, packet.events)
        end
        # Canonical order is schedule order for births, then stable live
        # species and particle order. Equal keys preserve contact chronology.
        ordinals = Dict(
            (cfg.births[i].population, cfg.births[i].id) => i for
            i = (before.issued+1):proposal.issued
        )
        sort!(
            events;
            by = e ->
                e.kind === :birth ? (0, ordinals[(e.population, e.id)]) :
                (e.population, st.order[e.population][e.id]),
            alg = Base.Sort.MergeSort,
        )
        fields, work = _my_update_fields(cfg, before, current, charge, surface)
        _my_finish!(cfg, migrated, fields)
        _my_collide!(cfg, migrated, proposal.step, workspace)
        totals = _my_totals(before.totals, events)
        frame = _MYFrame(
            fields,
            migrated,
            charge,
            surface,
            totals,
            proposal.issued,
            proposal.time,
            proposal.step,
        )
        (; frame, current, events, work)
    end
end

function step!(st::DistributedMaterialYeePIC{D}; substeps::Integer = 1) where {D}
    return _mym_lock(st, (:step, substeps)) do
        opening, cfg = st.frame, st.configuration
        steps, current, events, workspace = _mym_stage(st.comm, "macro preflight") do
            1 <= substeps <= typemax(Int) - opening.step ||
                throw(ArgumentError("$_MYMPI requires a positive representable substep count"))
            (
                Int(substeps),
                _my_current(opening.fields),
                _MYEvent{D}[],
                _my_collision_workspace(cfg, opening.species),
            )
        end
        before, work = opening, zero(_CompositeQ)
        for _ = 1:steps
            result = _mym_interval(st, before, workspace)
            prior = work
            work = _mym_stage(st.comm, "macro accumulation") do
                append!(events, result.events)
                for d = 1:3
                    current[d] .+= result.current[d]
                end
                prior + result.work
            end
            before = result.frame
        end
        closing, integrated = before, work
        contributions = _mpi_all_records(st.comm, _MYMPI) do
            (;
                kinetic = _my_kinetic(cfg, closing.species) - _my_kinetic(cfg, opening.species),
                transfers = _my_transfers(workspace),
            )
        end
        receipt = _mym_stage(st.comm, "signed work") do
            field = _my_field_energy(cfg, closing.fields) - _my_field_energy(cfg, opening.fields)
            transfers = if workspace === nothing
                nothing
            else
                map(eachindex(cfg.initial)) do s
                    reduce(_my_add_transfer, (p.transfers[s] for p in contributions))
                end
            end
            kinetic = sum(p -> p.kinetic, contributions)
            ledger = _my_work_balance(field, kinetic, integrated, events, transfers)
            _my_receipt(opening, steps, cfg.dt, events, current, ledger, transfers)
        end
        st.frame, st.receipt = before, receipt
        st
    end
end

function _mym_serial(st::DistributedMaterialYeePIC{D,T,C}, frame, receipt) where {D,T,C}
    return MaterialYeePIC{D,T,C}(st.configuration, frame, receipt, Threads.Atomic{Bool}(false))
end

# Only setup and I/O assemble global particle state. The root generates
# the same portable payload as the serial owner, verified by serial replay.
function _mym_global(st)
    messages = _mym_stage(st.comm, "checkpoint rows") do
        previous = st.receipt === nothing ? nothing : st.receipt.opening.species
        current = st.frame.species
        packets = [UInt8[] for _ = 1:st.ranks]
        packets[1] = _serialize_mpi_payload((; previous, current))
        packets
    end
    incoming = _mpi_alltoallv_bytes(messages, st.comm)
    return _mym_stage(st.comm, "ordered inventory") do
        st.rank == 0 || return nothing
        rows = [_deserialize_mpi_payload(NamedTuple, chunk) for chunk in incoming]
        ps = _mym_merge(st, map(p -> p.current, rows))
        f = _mym_frame(st.frame, ps)
        r = st.receipt
        if r !== nothing
            old = _mym_merge(st, map(p -> p.previous, rows))
            r = _mym_receipt(r, _mym_frame(r.opening, old))
        end
        _mym_serial(st, f, r)
    end
end

function material_yee_snapshot(st::DistributedMaterialYeePIC)
    return _mym_lock(st, :snapshot) do
        _mym_stage(st.comm, "owned snapshot") do
            snap = material_yee_snapshot(_mym_serial(st, st.frame, st.receipt))
            merge(snap, (; rank = st.rank, ranks = st.ranks, ownership = :x_slab))
        end
    end
end

function material_yee_diagnostics(st::DistributedMaterialYeePIC)
    return _mym_lock(st, :diagnostics) do
        report = _mym_stage(st.comm, "owned diagnostics") do
            material_yee_diagnostics(_mym_serial(st, st.frame, st.receipt))
        end
        contributions = _mpi_all_records(st.comm, _MYMPI) do
            (; kinetic = report.kinetic_energy, counts = map(p -> length(p.weight), st.frame.species))
        end
        _mym_stage(st.comm, "global diagnostics") do
            merge(
                report,
                (
                    kinetic_energy = sum(p -> p.kinetic, contributions),
                    counts_by_rank = map(p -> p.counts, contributions),
                ),
            )
        end
    end
end

function save_checkpoint(path::AbstractString, st::DistributedMaterialYeePIC)
    return _mym_lock(st, (:checkpoint, String(path))) do
        global_model = _mym_global(st)
        _mym_stage(st.comm, "checkpoint publication") do
            st.rank == 0 && save_checkpoint(path, global_model)
            path
        end
    end
end

function archive_run(
    path::AbstractString,
    st::DistributedMaterialYeePIC;
    rank_layout::AbstractString = "material Yee x slabs, $(st.ranks) ranks",
    kwargs...,
)
    return _mym_lock(st, (:archive, String(path), rank_layout, (; kwargs...))) do
        global_model = _mym_global(st)
        _mym_stage(st.comm, "archive publication") do
            st.rank == 0 && archive_run(path, global_model; rank_layout, kwargs...)
            path
        end
    end
end

function _mym_load!(st, path, archive)
    return _mym_lock(st, (:restore, String(path), archive)) do
        saved = _mpi_root_record(st.comm, _MYMPI) do
            _mpi_serial_payload(path, archive)
        end
        frame, receipt = _mym_stage(st.comm, "restore and repartition") do
            model = _mym_serial(st, st.frame, st.receipt)
            _mym_partition(model, saved, st.rank, st.ranks)
        end
        st.frame, st.receipt = frame, receipt
        st
    end
end

load_checkpoint!(st::DistributedMaterialYeePIC, path::AbstractString) = _mym_load!(st, path, false)
load_archive!(st::DistributedMaterialYeePIC, path::AbstractString) = _mym_load!(st, path, true)
