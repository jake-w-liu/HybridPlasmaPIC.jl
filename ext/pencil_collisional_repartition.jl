# Hold both models, check that they fit together and run `f(comm)`.
function _pencil_collision_live_repartition(f, destination, source, agree, context)
    return _pencil_collision_operation(source, context) do
        comm = source.g.fft.comm
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "communicator and stream policy") do
            MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
                ArgumentError(
                    "collisional repartition requires identical or congruent communicators",
                ),
            )
            (source.collision_seed === nothing) == (destination.collision_seed === nothing) ||
                throw(
                    ArgumentError(
                        "collisional repartition requires matching rank or global streams",
                    ),
                )
        end
        return _pencil_collision_operation(destination, context) do
            agree(source, source.species, context)
            agree(destination, destination.species, context; ready = false)
            return f(comm)
        end
    end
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
        context,
    ) do comm
        nranks = Int(MPI.Comm_size(comm))
        clock, exact, _ = _agree_configuration(comm, context) do
            origin = family.configuration(source, nranks)
            target = family.configuration(destination, nranks)
            saved, present = origin.inner_config.owned_ranges, target.inner_config.owned_ranges
            policy = _pencil_collision_redistribution_policy(
                destination,
                saved != present || rng_redistribution !== nothing,
                rng_redistribution,
            )
            remapped = merge(origin.inner_config, (; owned_ranges = present))
            _pencil_checkpoint_matches(
                merge(origin, (; inner_config = remapped)),
                target,
                "Pencil collisional PIC",
            )
            return _pencil_collision_checkpoint_phase(source), saved == present, policy
        end
        inner = family.prepare(destination.inner, source.inner, context; standalone = false)
        _pencil_collision_check_endpoint(destination, clock, inner.particles, context)
        rng = _pencil_live_rank_rng(destination, source, exact, clock, family.tag, comm, context)
        return _pencil_collision_publish_prepared!(
            family.publish,
            destination,
            (; inner, rng),
            clock,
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
        configuration = _pencil_ces_checkpoint_config,
        prepare = _pencil_es_prepare_live_repartition,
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
        configuration = _pencil_cem_checkpoint_config,
        prepare = _pencil_empic_prepare_live_repartition,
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
        context,
    ) do comm
        nranks = Int(MPI.Comm_size(comm))
        _, clock = _agree_configuration(comm, context) do
            origin = _pencil_hybrid_checkpoint_config(source.inner, nranks, source)
            target = _pencil_hybrid_checkpoint_config(destination.inner, nranks, destination)
            isequal(target, merge(origin, (owned_ranges = target.owned_ranges,))) || throw(
                ArgumentError("collisional hybrid repartition requires matching configuration"),
            )
            phase = _pencil_hybrid_saved_clock(source.inner, source)
            _pencil_chy_validate_checkpoint_phase(source, phase)
            target, phase
        end
        saved = _pencil_hybrid_prepare_live_repartition(destination.inner, source.inner, context)
        _pencil_hybrid_restore_prepared!(
            destination.inner,
            merge(saved, (; clock)),
            destination,
            context,
        )
        return destination
    end
end
