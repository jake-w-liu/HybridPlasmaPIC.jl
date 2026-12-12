_pencil_live_rng_roles(st) = (st.rng, st.candidate_rng)
_pencil_live_rng_roles(::DistributedCollisionalHybrid) = ()

# Wrapper and FFT scratch must be detached from the other live model.
function _pencil_collision_transfer_workspace(st)
    arrays = AbstractArray[st.species, st.workspace.populations]
    append!(arrays, _pencil_repartition_grid_workspace(st.g))
    for rng in _pencil_live_rng_roles(st)
        append!(arrays, _pencil_collision_rng_buffers(rng))
    end
    for work in st.workspace.populations
        append!(arrays, (work.velocity..., HybridPlasmaPIC._coulomb_index_arrays(work)...))
    end
    return arrays
end

function _pencil_collision_transfer_references(inner)
    return (
        _pencil_repartition_grid_arrays(inner.g)...,
        _pencil_repartition_layout_arrays(inner._layout)...,
    )
end

_pencil_collision_transfer_references(inner::DistributedHybrid) =
    _pencil_hybrid_transfer_references(inner)

function _pencil_collision_transfer_storage(destination, source, inner_arrays)
    function storage(st)
        metadata = (st.identities,)
        if st.coulomb_log isa AbstractArray
            metadata = (metadata..., st.coulomb_log, st.log_binding)
        end
        return (
            workspace = _pencil_collision_transfer_workspace(st),
            inner = inner_arrays(st.inner),
            references = _pencil_collision_transfer_references(st.inner),
            metadata = metadata,
        )
    end
    for from in _pencil_live_rng_roles(source), to in _pencil_live_rng_roles(destination)
        from === nothing ||
            from !== to ||
            throw(ArgumentError("live collisional repartition RNGs must be independent"))
    end
    inputs, outputs = storage(source), storage(destination)
    for (own, other) in ((inputs, outputs), (outputs, inputs))
        groups = (other.workspace, other.inner, other.references, other.metadata)
        references = Iterators.flatten(groups)
        _pencil_repartition_check_aliases(own.workspace, references)
        for array in Iterators.flatten((own.inner, own.references)), metadata in other.metadata
            _pencil_repartition_alias(array, metadata) && throw(
                ArgumentError("collisional repartition storage overlaps other collision metadata"),
            )
        end
    end
    return nothing
end

function _pencil_collision_live_repartition(f, destination, source, agree, inner_arrays, context)
    return _pencil_collision_operation(source, context) do
        comm = source.g.fft.comm
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "communicator and stream policy") do
            MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
                ArgumentError(
                    "collisional repartition requires identical or congruent communicators",
                ),
            )
            source.g === source.inner.g && destination.g === destination.inner.g ||
                throw(ArgumentError("collisional repartition requires each wrapper's owned grid"))
            (source.collision_seed === nothing) == (destination.collision_seed === nothing) ||
                throw(
                    ArgumentError(
                        "collisional repartition requires matching rank or global streams",
                    ),
                )
        end
        return _pencil_collision_operation(destination, context) do
            agree(source, source.species, context)
            agree(destination, destination.species, context; ready = false, values = false)
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "collision storage admission") do
                _pencil_collision_transfer_storage(destination, source, inner_arrays)
                _pencil_collision_cell_admission(source.inner, source.species)
            end
            return f(comm)
        end
    end
end

function _pencil_live_collision_moments(destination, source, particles, context; roles = nothing)
    comm = source.g.fft.comm
    delta = HybridPlasmaPIC._mpi_collective_stage(comm, context, "routed collision particles") do
        _pencil_collision_cell_admission(destination.inner, particles)
        roles === nothing || roles(destination, particles)
        incoming = _pencil_collision_repartition_moments(destination.inner, particles)
        original = _pencil_collision_repartition_moments(source.inner, source.species)
        map(-, incoming, original)
    end
    return _pencil_collision_check_repartition_moments(comm, delta, context)
end

function _pencil_live_rank_rng(destination, source, exact, phase, tag, comm, context)
    source.rng === nothing && return nothing
    if exact
        return HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank RNG snapshot") do
            deepcopy(source.rng)
        end
    end
    digest, gathered = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank RNG digest") do
        encoded = HybridPlasmaPIC._serialize_mpi_payload(source.rng)
        local_digest = HybridPlasmaPIC.SHA.sha256(encoded)
        receive = Vector{UInt8}(
            undef,
            Base.checked_mul(length(local_digest), Int(MPI.Comm_size(comm))),
        )
        local_digest, receive
    end
    MPI.Allgather!(digest, gathered, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "destination rank RNG") do
        # Use a separate deterministic generation name for an in-memory source.
        # Its layout and completed phase replace the checkpoint generation ID.
        identity = (source.inner._layout.by_rank, destination.inner._layout.by_rank, phase)
        encoded = HybridPlasmaPIC._serialize_mpi_payload(identity)
        generation = "live_" * bytes2hex(HybridPlasmaPIC.SHA.sha256(encoded))
        rank_sha256 = ntuple(Int(MPI.Comm_size(comm))) do r
            bytes2hex(view(gathered, (32*(r-1)+1):(32r)))
        end
        return _pencil_collision_redistributed_rng(destination, (; generation, rank_sha256), tag)
    end
end

function _pencil_live_collisional_pic!(destination, source, family, context, rng_redistribution)
    return _pencil_collision_live_repartition(
        destination,
        source,
        family.agreement,
        family.arrays,
        context,
    ) do comm
        nranks = Int(MPI.Comm_size(comm))
        phase, elapsed, exact, _ = _agree_configuration(comm, context) do
            origin = family.configuration(source, nranks)
            target = family.configuration(destination, nranks)
            ranges = (owned_ranges = target.inner_config.owned_ranges,)
            remapped = merge(origin.inner_config, ranges)
            exact = origin.inner_config.owned_ranges == target.inner_config.owned_ranges
            policy = _pencil_collision_redistribution_policy(
                destination,
                !exact || rng_redistribution !== nothing,
                rng_redistribution,
            )
            prepared_phase = _pencil_collision_checkpoint_phase(source)
            record = merge(origin, (inner_config = remapped,), prepared_phase)
            T = eltype(destination.g.L)
            _pencil_collision_checkpoint_common(record, destination, target, T)
            exact_elapsed =
                destination.step_policy === :variable ? prepared_phase.source_elapsed :
                zero(Rational{BigInt})
            return prepared_phase, exact_elapsed, exact, policy
        end
        inner = family.prepare(destination.inner, source.inner, context)
        rng = _pencil_live_rank_rng(destination, source, exact, phase, family.tag, comm, context)
        saved = (
            inner = inner,
            rng = rng,
            source_time = phase.source_time,
            source_count = phase.source_count,
            collision_epoch = get(phase, :collision_epoch, zero(UInt64)),
        )
        _pencil_live_collision_moments(
            destination,
            source,
            inner.particles,
            context;
            roles = family.roles,
        )
        extra = _pencil_collision_prepare_extra(destination, phase, inner, context)
        return _pencil_collision_publish_prepared!(
            family.publish,
            destination,
            merge(saved, extra),
            elapsed,
        )
    end
end

"""
    repartition_espic!(destination, source; rng_redistribution=nothing)

Collectively transfer a completed native collisional electrostatic PIC state
on identical or congruent communicators. Global collision keys keep their
epoch. Stock rank RNGs keep their state on identical ordered ownership and
require `:sha256_destination_rank_reseed_v1` on a changed layout.
"""
function HybridPlasmaPIC.repartition_espic!(
    destination::DistributedCollisionalElectrostaticPIC,
    source::DistributedCollisionalElectrostaticPIC;
    rng_redistribution = nothing,
)
    family = (
        tag = _PENCIL_CES_POLICY.tag,
        agreement = _pencil_ces_agreement,
        arrays = _pencil_es_transfer_arrays,
        configuration = _pencil_ces_checkpoint_config,
        prepare = _pencil_es_prepare_live_repartition,
        roles = _pencil_ces_roles,
        publish = _pencil_es_restore_prepared!,
    )
    context = "Distributed collisional ES repartition"
    return _pencil_live_collisional_pic!(destination, source, family, context, rng_redistribution)
end

"""
    repartition_empic!(destination, source; rng_redistribution=nothing)

Collectively transfer a completed native collisional electromagnetic PIC state
on identical or congruent communicators. Global collision keys keep their
epoch. Stock rank RNGs keep their state on identical ordered ownership and
require `:sha256_destination_rank_reseed_v1` on a changed layout.
"""
function HybridPlasmaPIC.repartition_empic!(
    destination::DistributedCollisionalEMPIC,
    source::DistributedCollisionalEMPIC;
    rng_redistribution = nothing,
)
    family = (
        tag = _PENCIL_CEM_POLICY.tag,
        agreement = _pencil_cem_agreement,
        arrays = _pencil_empic_transfer_arrays,
        configuration = _pencil_cem_checkpoint_config,
        prepare = _pencil_empic_prepare_live_repartition,
        roles = _pencil_cem_roles,
        publish = _pencil_empic_restore_prepared!,
    )
    context = "Distributed collisional EMPIC repartition"
    return _pencil_live_collisional_pic!(destination, source, family, context, rng_redistribution)
end

"""
    repartition_hybrid!(destination, source)

Collectively transfer a completed seeded native collisional hybrid state,
including the absolute collision epoch and the thermal and antenna histories.
Both wrappers must have matching Coulomb and global seed policies on identical
or congruent communicators. See `docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md`.
"""
function HybridPlasmaPIC.repartition_hybrid!(
    destination::DistributedCollisionalHybrid,
    source::DistributedCollisionalHybrid,
)
    context = "Distributed collisional hybrid repartition"
    return _pencil_collision_live_repartition(
        destination,
        source,
        _pencil_chy_agreement,
        _pencil_hybrid_transfer_arrays,
        context,
    ) do comm
        nranks = Int(MPI.Comm_size(comm))
        phases = _agree_configuration(comm, context) do
            origin = _pencil_hybrid_checkpoint_config(source.inner, nranks, source)
            target = _pencil_hybrid_checkpoint_config(destination.inner, nranks, destination)
            isequal(target, merge(origin, (owned_ranges = target.owned_ranges,))) || throw(
                ArgumentError("collisional hybrid repartition requires matching configuration"),
            )
            source.stream_policy in
            (_PENCIL_GLOBAL_COLLISION_POLICY, _PENCIL_PHILOX_COLLISION_POLICY) ||
                throw(ArgumentError("invalid distributed collisional hybrid stream policy"))
            return (_pencil_chy_checkpoint_phase(source),)
        end
        phase = only(phases)
        saved = _pencil_hybrid_prepare_live_repartition(destination.inner, source.inner, context)
        admitted = HybridPlasmaPIC._mpi_collective_stage(comm, context, "collision source phase") do
            state = merge(saved.state, (collision_source = phase,))
            _pencil_chy_validate_checkpoint_phase(destination, state)
            merge(saved, (state = state,))
        end
        _pencil_live_collision_moments(destination, source, admitted.particles, context)
        _pencil_hybrid_restore_prepared!(destination.inner, admitted, destination, context)
        return destination
    end
end
