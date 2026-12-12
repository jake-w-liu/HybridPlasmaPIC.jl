function _pencil_cem_zero_budget()
    z = zero(Rational{BigInt})
    return (energy = z, momentum = (z, z, z))
end

function _pencil_cem_zero_half_work()
    zero_budget = _pencil_cem_zero_budget()
    return (synchronous = zero_budget, carried = zero_budget)
end

function _pencil_cem_zero_endpoint_work()
    z = _pencil_cem_zero_half_work()
    return _PencilCEMEndpointWork((z, z, z, z, nothing))
end

_pencil_cem_budget_add(a, b) = HybridPlasmaPIC._ces_budget_op(+, a, b)
_pencil_cem_half_add(a, b) = (
    synchronous = _pencil_cem_budget_add(a.synchronous, b.synchronous),
    carried = _pencil_cem_budget_add(a.carried, b.carried),
)
_pencil_cem_particle_budget(species) = HybridPlasmaPIC._ces_budget(species, zero(Rational{BigInt}))

_pencil_cem_finite_budget(budget) =
    all(q -> denominator(q) > 0, (budget.energy, budget.momentum...))

function _pencil_cem_validate_work(st, work, count, last_dt)
    _pencil_cem_records_work(st) || return nothing
    work isa _PencilCEMEndpointWork || throw(ArgumentError("collisional EMPIC work layout differs"))
    if iszero(count)
        isequal(work, _pencil_cem_zero_endpoint_work()) ||
            throw(ArgumentError("initial collisional EMPIC endpoint work must be zero"))
        return nothing
    end
    symmetric = _pencil_cem_symmetric(st)
    if symmetric
        HybridPlasmaPIC._collisional_empic_half_duration(last_dt)
    else
        z = _pencil_cem_zero_budget()
        work.opening == _pencil_cem_zero_half_work() && all(
            receipt -> receipt.synchronous == z,
            (work.closing, work.previous, work.cumulative),
        ) || throw(ArgumentError("field-then-Coulomb work requires only a carried closing impulse"))
    end
    before = work.closing_before
    before !== nothing && _pencil_cem_finite_budget(before) && before.energy >= 0 ||
        throw(ArgumentError("invalid carried kinetic budget before the closing EMPIC collision"))
    for receipt in (work.opening, work.closing, work.previous, work.cumulative)
        _pencil_cem_finite_budget(receipt.synchronous) &&
            _pencil_cem_finite_budget(receipt.carried) ||
            throw(ArgumentError("invalid exact collisional EMPIC endpoint work"))
    end
    closing = _pencil_cem_budget_add(before, work.closing.carried)
    closing.energy >= 0 &&
        work.cumulative ==
        _pencil_cem_half_add(_pencil_cem_half_add(work.previous, work.opening), work.closing) ||
        throw(ArgumentError("collisional EMPIC work ledger differs"))
    if count == 1
        work.previous == _pencil_cem_zero_half_work() &&
            (!symmetric || work.opening.synchronous == work.opening.carried) ||
            throw(ArgumentError("first EMPIC collision has inconsistent opening work"))
    end
    return nothing
end

function _pencil_cem_collision_storage(st::DistributedCollisionalEMPIC{T}, species) where {T}
    HybridPlasmaPIC._validate_local_coulomb_species(species, Val(3), T)
    HybridPlasmaPIC._validate_coulomb_workspace(
        st.workspace,
        species,
        T,
        _pencil_collision_cells(st.inner),
        st.coulomb_log,
    )
    _pencil_cem_roles(st, species === st.inner._staged ? () : species)
    return nothing
end

@inline function _pencil_cem_endpoint_kick(velocity, emitted, p, factor, lag)
    electric, magnetic = emitted
    E = ntuple(d -> electric[d][p], Val(3))
    B = ntuple(d -> magnetic[d][p], Val(3))
    return HybridPlasmaPIC._collisional_empic_phase_kick(velocity, E, B, factor, lag)
end

@inline function _pencil_cem_store_velocity!(ps, p, velocity)
    for d = 1:3
        ps.v[d][p] = velocity[d]
    end
    return nothing
end

function _pencil_cem_velocity_budget(weighted_mass, before, after)
    Q = HybridPlasmaPIC._exact_rational
    return (
        energy = weighted_mass * HybridPlasmaPIC._collisional_empic_speed2_change(before, after) /
                 2,
        momentum = map((a, b) -> weighted_mass * (Q(b) - Q(a)), before, after),
    )
end

function _pencil_cem_prepare_half!(particles, participants, gathers, lag::T) where {T}
    carried = Vector{Vector{NTuple{3,T}}}(undef, length(participants))
    synchronous = gathers === nothing ? carried : similar(carried)
    for (k, j) in enumerate(participants)
        ps = particles[j]
        old = [HybridPlasmaPIC._collisional_empic_velocity(ps, p) for p in eachindex(ps.weight)]
        carried[k] = old
        gathers === nothing && continue
        values = similar(old)
        fields = (gathers[1][k], gathers[2][k])
        factor = HybridPlasmaPIC._validated_boris_factor(ps)
        for p in eachindex(ps.weight)
            at_integer = if HybridPlasmaPIC._particle_stored_zero(ps.weight[p])
                old[p]
            else
                _pencil_cem_endpoint_kick(old[p], fields, p, factor, lag)
            end
            values[p] = at_integer
            _pencil_cem_store_velocity!(ps, p, at_integer)
        end
        synchronous[k] = values
    end
    return carried, synchronous
end

function _pencil_cem_finish_half!(particles, participants, gathers, lag, carried, synchronous)
    Q = HybridPlasmaPIC._exact_rational
    synced_work = stored_work = _pencil_cem_zero_budget()
    for (k, j) in enumerate(participants)
        ps = particles[j]
        fields = gathers === nothing ? nothing : (gathers[1][k], gathers[2][k])
        factor = HybridPlasmaPIC._validated_boris_factor(ps)
        mass = Q(ps.m)
        for p in eachindex(ps.weight)
            old = carried[k][p]
            before = synchronous[k][p]
            after = HybridPlasmaPIC._collisional_empic_velocity(ps, p)
            if isequal(before, after)
                _pencil_cem_store_velocity!(ps, p, old)
            else
                next =
                    fields === nothing ? after :
                    _pencil_cem_endpoint_kick(after, fields, p, factor, -lag)
                _pencil_cem_store_velocity!(ps, p, next)
                iszero(ps.weight[p]) && continue
                weighted_mass = mass * Q(ps.weight[p])
                synced_work = _pencil_cem_budget_add(
                    synced_work,
                    _pencil_cem_velocity_budget(weighted_mass, before, after),
                )
                if fields !== nothing
                    stored_work = _pencil_cem_budget_add(
                        stored_work,
                        _pencil_cem_velocity_budget(weighted_mass, old, next),
                    )
                end
            end
        end
    end
    return (synchronous = synced_work, carried = gathers === nothing ? synced_work : stored_work)
end

function _pencil_cem_half!(
    st::DistributedCollisionalEMPIC{T},
    particles,
    duration,
    fast_interval,
    step,
    family,
    context,
) where {T}
    comm, inner = st.g.fft.comm, st.inner
    lag = fast_interval / 2
    participants =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "integer-time collision inventory") do
            counts = HybridPlasmaPIC._collisional_empic_endpoint_counts(
                particles,
                st.coulomb_log,
                inner.mobile,
                T,
            )
            findall(!iszero, counts)
        end
    gathers = if iszero(lag)
        nothing
    else
        fields = inner._candidate
        _pencil_empic_curl!(inner, fields.E, context)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "integer-time magnetic centering") do
            _pencil_empic_magnetic!(inner._Bc, fields.B, inner._curl, fast_interval, zero(T))
        end
        _pencil_gather_fields(
            (fields.E, inner._Bc),
            view(particles, participants),
            st.g,
            inner._layout,
            context,
            inner.shape,
            Val(false),
        )
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "synchronized electromagnetic Coulomb half",
    ) do
        carried, synchronous = _pencil_cem_prepare_half!(particles, participants, gathers, lag)
        _pencil_collision_apply!(st, particles, duration, step, family, true)
        # The opening half feeds the drift current before the usual endpoint
        # publication checks. Admit fixed rows at this boundary as well.
        for (i, ps) in enumerate(particles)
            HybridPlasmaPIC._require_finite_particle_velocities(ps, "distributed EMPIC collision")
            st.mobile_binding[i] || _pencil_empic_require_fixed_rest(ps)
        end
        _pencil_cem_finish_half!(particles, participants, gathers, lag, carried, synchronous)
    end
end

function _pencil_cem_reduce_work(st, opening, closing, closing_before, h, step, context)
    comm = st.g.fft.comm
    baseline =
        (_pencil_cem_zero_half_work(), _pencil_cem_zero_half_work(), _pencil_cem_zero_budget())
    add(a, b) = (
        _pencil_cem_half_add(a[1], b[1]),
        _pencil_cem_half_add(a[2], b[2]),
        _pencil_cem_budget_add(a[3], b[3]),
    )
    initial, endpoint, before = _pencil_exact_sum(
        comm,
        context,
        "local EMPIC collision work",
        "global EMPIC collision work",
        baseline,
        add,
    ) do
        opening, closing, closing_before
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "accepted EMPIC collision ledger",
    ) do
        previous = st.endpoint_work.cumulative
        cumulative = _pencil_cem_half_add(_pencil_cem_half_add(previous, initial), endpoint)
        work = _PencilCEMEndpointWork((initial, endpoint, previous, cumulative, before))
        _pencil_cem_validate_work(st, work, step, h)
        work
    end
end
