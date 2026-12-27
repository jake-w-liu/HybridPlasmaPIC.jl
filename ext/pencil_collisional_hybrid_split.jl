# The native predictor is dead during a collision half. Reuse its per-species rows for carried
# velocities, after resizing to the migrated particle counts. The gathers stay unchanged until the
# collisions have finished. As in the serial model, the electric field of the scattered velocities
# serves the way back to the carried velocities as well as the next kick.
function _pencil_chy_half!(st, particles, duration, lag, step, family, context)
    inner = st.inner
    comm = st.g.fft.comm
    direct =
        family == _PENCIL_CHY_STAGES.opening &&
        HybridPlasmaPIC._hybrid_integer_opening(st.split, step == 1)
    scratch = inner._vpred
    electric, magnetic = if iszero(lag)
        # No phase map before priming. Neither gather argument is read.
        scratch, scratch
    else
        _pencil_hybrid_gather(inner, particles, context)
    end
    zero_energy = first(HybridPlasmaPIC._zero_collisional_hybrid_work())
    synchronous, updated =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "synchronized Coulomb half") do
            for (ps, vp, ep, bp) in zip(particles, scratch, electric, magnetic)
                foreach(copyto!, vp, ps.v)
                iszero(lag) || HybridPlasmaPIC._collisional_hybrid_map!(ps, ep, bp, lag)
            end
            _pencil_collision_apply!(st, particles, duration, step, family, true)
            energy, moved = zero_energy, false
            for (ps, vp, ep, bp) in zip(particles, scratch, electric, magnetic)
                gain, any_moved =
                    HybridPlasmaPIC._collisional_hybrid_scattered(ps, vp, 0, ep, bp, lag)
                energy += gain
                moved |= any_moved
            end
            energy, moved
        end
    # All ranks must enter the moment and FFT collectives together, including owners with no changed
    # ions or no markers at all.
    if MPI.Allreduce(Int(updated), MPI.MAX, comm) == 0
        direct && return zero_energy, zero_energy
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "unchanged Coulomb velocities") do
            foreach((ps, vp) -> foreach(copyto!, ps.v, vp), particles, scratch)
        end
        return zero_energy, zero_energy
    end
    _pencil_hybrid_integer_fields!(inner, particles, zero(duration), context)
    iszero(lag) && return synchronous, synchronous
    force, field = _pencil_hybrid_gather(inner, particles, context)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "carried Coulomb velocities") do
        carried = zero_energy
        for (ps, vp, ep, bp) in zip(particles, scratch, force, field)
            carried += HybridPlasmaPIC._collisional_hybrid_carried!(ps, vp, 0, ep, bp, lag, direct)
        end
        synchronous, carried
    end
end

function _pencil_hybrid_opening_particles!(
    st::DistributedCollisionalHybrid,
    staged,
    h,
    step,
    context,
)
    _pencil_chy_synchronized(st) || return nothing
    lag = st.inner.last_dt[] / 2
    return _pencil_chy_half!(st, staged, h / 2, lag, step, _PENCIL_CHY_STAGES.opening, context)
end

# Combine the two small receipts in one reduction. No public source history
# changes before pressure, antenna, migration and publication checks succeed.
function _pencil_hybrid_source_work(
    st::DistributedCollisionalHybrid,
    opening,
    closing,
    step,
    context,
)
    _pencil_chy_synchronized(st) || return nothing
    comm = st.g.fft.comm
    zero_work = HybridPlasmaPIC._zero_collisional_hybrid_work()
    combine(a, b) = (map(+, a[1], b[1]), map(+, a[2], b[2]))
    initial, endpoint = _pencil_exact_sum(
        comm,
        context,
        "local hybrid Coulomb receipts",
        "global hybrid Coulomb receipts",
        (zero_work, zero_work),
        combine,
    ) do
        opening, closing
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "accepted Coulomb work") do
        cumulative = map(+, st.collision_work[3], initial, endpoint)
        receipts = (initial, endpoint, cumulative)
        HybridPlasmaPIC._validate_collisional_hybrid_work(st, receipts, step)
        return receipts
    end
end

function _pencil_hybrid_publish_work!(st::DistributedCollisionalHybrid, receipts)
    receipts === nothing || (st.collision_work = receipts)
    return nothing
end

function _pencil_chy_work_report(st)
    initial, endpoint, cumulative = st.collision_work
    return deepcopy((
        split_policy = st.split,
        last_initial_synchronous = initial[1],
        last_initial_carried = initial[2],
        last_endpoint_synchronous = endpoint[1],
        last_endpoint_carried = endpoint[2],
        cumulative_synchronous = cumulative[1],
        cumulative_carried = cumulative[2],
    ))
end

function HybridPlasmaPIC.collisional_hybrid_collision_work(
    st::DistributedCollisionalHybrid,
    species,
)
    context = "Distributed collisional hybrid work"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, species, context)
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "split work report") do
            _pencil_chy_synchronized(st) || throw(
                ArgumentError(
                    "collisional hybrid work requires split=:coulomb_field_coulomb, :coulomb_boris_coulomb or :coulomb_joined_boris_coulomb",
                ),
            )
            _pencil_chy_work_report(st)
        end
    end
end
