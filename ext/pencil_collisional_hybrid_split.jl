# The native predictor is dead during a collision half. Reuse its per-species
# rows for carried velocities, after resizing to the migrated particle counts.
# The gathers stay unchanged until the inverse frozen-field map has finished.
function _pencil_chy_half!(st, particles, duration, lag, step, family, context)
    inner = st.inner
    comm = st.g.fft.comm
    scratch = inner._vpred
    electric, magnetic = if iszero(lag)
        # No phase map before priming. Neither gather argument is read.
        scratch, scratch
    else
        f = inner._candidate
        _pencil_gather_fields(
            (_pencil_hybrid_force(f), f.B),
            particles,
            st.g,
            inner._layout,
            context,
            inner.shape,
            Val(false),
        )
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "synchronized Coulomb half") do
        for (ps, vp, ep, bp) in zip(particles, scratch, electric, magnetic)
            for d = 1:3
                copyto!(vp[d], ps.v[d])
            end
            iszero(lag) || HybridPlasmaPIC._collisional_hybrid_map!(ps, ep, bp, lag)
        end
        _pencil_collision_apply!(st, particles, duration, step, family, true)
        receipt = HybridPlasmaPIC._zero_collisional_hybrid_work()
        changed = false
        for (ps, vp, ep, bp) in zip(particles, scratch, electric, magnetic)
            HybridPlasmaPIC._require_finite_particle_velocities(ps, "pencil hybrid Coulomb half")
            work, updated = HybridPlasmaPIC._collisional_hybrid_unmap!(ps, vp, 0, ep, bp, lag)
            receipt = map(+, receipt, work)
            changed |= updated
        end
        return receipt, changed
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
    inner = st.inner
    previous = inner.last_dt[]
    work, changed = _pencil_chy_half!(
        st,
        staged,
        h / 2,
        previous / 2,
        step,
        _PENCIL_CHY_STAGES.opening,
        context,
    )
    # All ranks must enter the moment, FFT and predictor collectives together,
    # including owners with no changed ions or no markers at all.
    if MPI.Allreduce(Int(changed), MPI.MAX, st.g.fft.comm) != 0
        _pencil_hybrid_integer_fields!(inner, staged, previous, context)
    end
    return work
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
                ArgumentError("collisional hybrid work requires split=:coulomb_field_coulomb"),
            )
            _pencil_chy_work_report(st)
        end
    end
end
