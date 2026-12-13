# Only canonical configuration and the axisymmetric field are replicated
# during stepping. Dynamic particle rows use exact half-open toroidal sectors.
struct _TSEMFrame{T}
    phase::_TSEPhase{T}
    angular::Vector{Vector{_CompositeQ}}
    slots::Vector{Vector{Int}}
    time::T
    step::Int

    function _TSEMFrame(
        phase::_TSEPhase{T},
        angular::Vector{Vector{_CompositeQ}},
        slots::Vector{Vector{Int}},
        time::T,
        step::Int,
    ) where {T}
        return new{T}(phase, angular, slots, time, step)
    end
end

struct _TSEMHistory{T}
    current::_TSEMFrame{T}
    opening::Union{Nothing,_TSEMFrame{T}}
    last_dt::T
    initial_energy::_CompositeQ
    work::NTuple{4,_CompositeQ}
    wall_rounding::_CompositeQ
    wall_contacts::Int
    report::Union{Nothing,_TSEStepReport,_TSESpecularStepReport}
end

const _TSEMProvenance = @NamedTuple{id::Vector{UInt64}, tag::Vector{UInt32}}
_tsem_provenance(records) = _TSEMProvenance[deepcopy(r) for r in records]

"""
    DistributedToroidalSolidElectrostaticPIC <: AbstractIntegrator

Collective CPU solid-torus electrostatic PIC with toroidal-sector particle
ownership and a replicated axisymmetric grounded P1 field.
"""
mutable struct DistributedToroidalSolidElectrostaticPIC{T} <: AbstractIntegrator
    const comm::MPI.Comm
    const rank::Int
    const ranks::Int
    const mesh::ToroidalSolidGrid{T}
    const _factors::Vector{NTuple{2,T}}
    const _weights::Vector{Vector{T}}
    const _walls::Vector{NTuple{3,_CompositeQ}}
    const configuration::NamedTuple
    provenance::Vector{_TSEMProvenance}
    const particle_boundary::Symbol
    const max_wall_contacts::Int
    const busy::Threads.Atomic{Bool}
    history::_TSEMHistory{T}

    function DistributedToroidalSolidElectrostaticPIC(
        comm::MPI.Comm,
        rank::Int,
        ranks::Int,
        mesh::ToroidalSolidGrid{T},
        _factors::Vector{NTuple{2,T}},
        _weights::Vector{Vector{T}},
        _walls::Vector{NTuple{3,_CompositeQ}},
        configuration::NamedTuple,
        provenance::Vector{_TSEMProvenance},
        particle_boundary::Symbol,
        max_wall_contacts::Int,
        busy::Threads.Atomic{Bool},
        history::_TSEMHistory{T},
    ) where {T}
        return new{T}(
            comm,
            rank,
            ranks,
            mesh,
            _factors,
            _weights,
            _walls,
            configuration,
            provenance,
            particle_boundary,
            max_wall_contacts,
            busy,
            history,
        )
    end
end

const _TSEM_LABEL = "distributed solid toroidal PIC"
_tsem_stage(f, comm, label) = _mpi_collective_stage(f, comm, _TSEM_LABEL, label)

function _tsem_lock(f, st::DistributedToroidalSolidElectrostaticPIC{T}, operation) where {T}
    acquired = Threads.atomic_cas!(st.busy, false, true) == false
    try
        _tsem_stage(st.comm, "phase preflight") do
            acquired || throw(ArgumentError("$_TSEM_LABEL already has an active operation"))
            _mixed_mode(T)
            isequal(st._factors, st.configuration.factors) &&
                isequal(st._weights, st.configuration.weights) &&
                isequal(_tse_geometry_record(st.mesh), st.configuration.geometry) &&
                isequal(st._walls, _tse_polygon_walls(st.mesh)) ||
                throw(ArgumentError("$_TSEM_LABEL geometry or configuration changed"))
        end
        f0 = st.history.current
        _mym_agree(st.comm, (; operation, f0.time, f0.step))
        return f()
    finally
        acquired && Threads.atomic_xchg!(st.busy, false)
    end
end

function _tsem_owner(turn, ranks)
    0 <= turn < 1 || throw(ArgumentError("$_TSEM_LABEL requires turns in [0,1)"))
    return floor(Int, ranks * _exact_rational(turn))
end

_tsem_motion_rows(row, keep) =
    _TSEMotion(map(x -> x[keep], row.x), row.radial[keep], row.axial[keep])

function _tsem_partition_phase(phase::_TSEPhase{T}, angular, rank, ranks, time, step) where {T}
    slots = [findall(turn -> _tsem_owner(turn, ranks) == rank, row.x[3]) for row in phase.motion]
    motion = map(_tsem_motion_rows, phase.motion, slots)
    local_phase = _TSEPhase(motion, phase.potential, phase.charge, phase.field)
    return _TSEMFrame(local_phase, map(getindex, angular, slots), slots, time, step)
end

function _tsem_partition(saved, rank, ranks)
    current = _tsem_partition_phase(saved.motion, saved.ell, rank, ranks, saved.time, saved.step)
    opening =
        saved.opening === nothing ? nothing :
        _tsem_partition_phase(
            saved.opening,
            saved.ell,
            rank,
            ranks,
            saved.opening_time,
            saved.step - 1,
        )
    return _TSEMHistory(
        current,
        opening,
        saved.last_dt,
        saved.initial_energy,
        saved.work,
        _tse_saved_wall_totals(saved)...,
        saved.report,
    )
end

"""
    distributed_toroidal_solid_electrostatic_pic(model; comm=MPI.COMM_WORLD, checkpoint=nothing, archive=false)

Collectively partition the synchronized state of rank zero's initialized
solid-torus electrostatic PIC. A checkpoint path may supply the state
instead, with `archive=true` for a run archive. The serial configurations
on all ranks must match. The distributed model supports rejecting or
elastic stationary specular wall trajectories with fixed marker counts.
"""
function distributed_toroidal_solid_electrostatic_pic(
    model::ToroidalSolidElectrostaticPIC;
    comm::MPI.Comm = MPI.COMM_WORLD,
    checkpoint::Union{Nothing,AbstractString} = nothing,
    archive::Bool = false,
)
    ensure_mpi_initialized!()
    rank, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    arguments = _tsem_stage(comm, "serial configuration admission") do
        model.particle_boundary in (:reject, :specular) && !_tse_has_restitution(model) ||
            throw(ArgumentError("$_TSEM_LABEL admits rejecting or elastic specular walls"))
        _tse_storage(model, model.owners)
        checkpoint === nothing &&
            archive &&
            throw(ArgumentError("$_TSEM_LABEL archive bootstrap requires a checkpoint path"))
        (; path = checkpoint === nothing ? nothing : String(checkpoint), archive)
    end
    _mym_agree(comm, arguments)
    saved = _mym_reference(comm) do
        arguments.path === nothing && return _checkpoint_state(model)
        payload =
            arguments.archive ? load_run(arguments.path).state : deserialize(arguments.path)
        _validate_checkpoint_state(payload, model)
        payload
    end
    return _tsem_stage(comm, "initial sector ownership") do
        isequal(saved.configuration, model._configuration) ||
            throw(ArgumentError("$_TSEM_LABEL serial rank configurations differ"))
        cfg = deepcopy(saved.configuration)
        mesh = deepcopy(model.mesh)
        history = _tsem_partition(saved, rank, ranks)
        DistributedToroidalSolidElectrostaticPIC(
            comm,
            rank,
            ranks,
            mesh,
            copy(cfg.factors),
            deepcopy(cfg.weights),
            _tse_polygon_walls(mesh),
            cfg,
            _tsem_provenance(saved.provenance),
            model.particle_boundary,
            model.max_wall_contacts,
            Threads.Atomic{Bool}(false),
            history,
        )
    end
end

function _tsem_packet(motion, angular, slots, pick)
    return (
        motion = map(_tsem_motion_rows, motion, pick),
        angular = map(getindex, angular, pick),
        slots = map(getindex, slots, pick),
    )
end

function _tsem_merge(st::DistributedToroidalSolidElectrostaticPIC{T}, packets; owned) where {T}
    motion = _TSEMotion{T}[]
    angular = Vector{_CompositeQ}[]
    slots = Vector{Int}[]
    for population in eachindex(st._factors)
        row = _TSEMotion(ntuple(_ -> T[], 3), T[], T[])
        ell, indices = _CompositeQ[], Int[]
        for packet in packets
            p = packet.motion[population]
            foreach(append!, row.x, p.x)
            append!(row.radial, p.radial)
            append!(row.axial, p.axial)
            append!(ell, packet.angular[population])
            append!(indices, packet.slots[population])
        end
        count = length(indices)
        all(x -> length(x) == count, (row.x..., row.radial, row.axial, ell)) ||
            throw(ArgumentError("$_TSEM_LABEL routed canonical row lengths differ"))
        permutation = sortperm(indices)
        ordered = indices[permutation]
        inventory = length(st._weights[population])
        allunique(ordered) && all(i -> 1 <= i <= inventory, ordered) ||
            throw(ArgumentError("$_TSEM_LABEL routed slots are outside the immutable inventory"))
        if owned
            all(turn -> _tsem_owner(turn, st.ranks) == st.rank, row.x[3]) ||
                throw(ArgumentError("$_TSEM_LABEL received a particle outside its owned sector"))
        else
            ordered == 1:inventory ||
                throw(ArgumentError("$_TSEM_LABEL global particle inventory is incomplete"))
        end
        push!(motion, _tsem_motion_rows(row, permutation))
        push!(angular, ell[permutation])
        push!(slots, ordered)
    end
    return (; motion, angular, slots)
end

function _tsem_migrate(st, motion, angular, slots)
    outgoing = _tsem_stage(st.comm, "route canonical particle endpoints") do
        routes = [[Int[] for _ = 1:st.ranks] for _ in motion]
        for (p, row) in enumerate(motion), i in eachindex(row.radial)
            destination = _tsem_owner(row.x[3][i], st.ranks)
            push!(routes[p][destination+1], i)
        end
        map(1:st.ranks) do r
            pick = [rows[r] for rows in routes]
            any(!isempty, pick) || return UInt8[]
            _serialize_mpi_payload(_tsem_packet(motion, angular, slots, pick))
        end
    end
    incoming = _mpi_alltoallv_bytes(outgoing, st.comm)
    return _tsem_stage(st.comm, "assemble canonical particle endpoints") do
        packets =
            [_deserialize_mpi_payload(NamedTuple, bytes) for bytes in incoming if !isempty(bytes)]
        _tsem_merge(st, packets; owned = true)
    end
end

function _tsem_drift!(st, motion, angular, slots, h)
    Q = _exact_rational
    z = zero(_CompositeQ)
    contacts = 0
    rounding = time_width = meridian_error = omitted = snap = z
    for (k, row) in enumerate(motion), i in eachindex(row.radial)
        point, vr, vz, ell = _tse_point(row, i), row.radial[i], row.axial[i], angular[k][i]
        if st.particle_boundary === :specular
            point, vr, vz, wall = _tse_specular_drift(
                st.mesh,
                st._walls,
                point,
                vr,
                vz,
                ell,
                h,
                st.max_wall_contacts,
                nothing,
            )
            contacts = Base.checked_add(contacts, wall.count)
            rounding += Q(st._factors[k][2]) * Q(st._weights[k][slots[k][i]]) * wall.work
            time_width = max(time_width, wall.time_width)
            meridian_error = max(meridian_error, wall.position_bound)
            omitted = max(omitted, wall.omitted)
            snap = max(snap, wall.endpoint_snap)
            row.axial[i] = vz
        else
            point, vr = _tse_free_drift(st.mesh, st._walls, point, vr, vz, ell, h)
        end
        for d = 1:3
            row.x[d][i] = point[d]
        end
        row.radial[i] = vr
    end
    return _TSEWallReport((contacts, rounding, time_width, meridian_error, omitted, snap))
end

function _tsem_inventory_charge(st, slots)
    Q = _exact_rational
    return sum(eachindex(slots); init = zero(_CompositeQ)) do k
        Q(st._factors[k][1]) * sum(i -> Q(st._weights[k][i]), slots[k]; init = zero(_CompositeQ))
    end
end

function _tsem_local_charge(st, motion, slots)
    charge = _tse_charge(st, motion, slots)
    sum(charge) == _tsem_inventory_charge(st, slots) ||
        throw(ArgumentError("$_TSEM_LABEL local P1 deposition fails integrated charge accounting"))
    return charge
end

function _tsem_wall_reduce(packets)
    wall = first(packets).wall
    for i = 2:length(packets)
        row = packets[i].wall
        wall = _TSEWallReport((
            Base.checked_add(wall.contacts, row.contacts),
            wall.rounding + row.rounding,
            max(wall.max_time_width, row.max_time_width),
            max(wall.max_meridian_error, row.max_meridian_error),
            max(wall.max_omitted_displacement, row.max_omitted_displacement),
            max(wall.max_endpoint_snap, row.max_endpoint_snap),
        ))
    end
    return wall
end

# Reduce arbitrary-precision sparse rows only on rank zero. All ranks
# receive the same exact assembled charge and represented potential.
function _tsem_collect_opening(f, st)
    sent = _tsem_stage(st.comm, "encode owned charge and work") do
        bytes = _serialize_mpi_payload(f())
        packets = [UInt8[] for _ = 1:st.ranks]
        packets[1] = bytes
        packets
    end
    return _mpi_alltoallv_bytes(sent, st.comm)
end

function _tsem_field(st::DistributedToroidalSolidElectrostaticPIC{T}, phase, incoming) where {T}
    cfg = st.configuration
    return _mym_reference(st.comm) do
        packets = [_deserialize_mpi_payload(NamedTuple, bytes) for bytes in incoming]
        charge = zeros(_CompositeQ, length(phase.charge))
        counts = zeros(Int, length(st._factors))
        for packet in packets
            _mym_add!(charge, packet.charge)
            counts .= Base.checked_add.(counts, packet.counts)
        end
        counts == length.(st._weights) &&
            sum(charge) == sum(phase.charge) &&
            sum(p -> p.opening_angular, packets) == sum(p -> p.closing_angular, packets) || throw(
            ArgumentError("$_TSEM_LABEL particle, charge or angular momentum inventory changed"),
        )
        potential = zeros(T, length(charge))
        field = toroidal_solid_poisson!(
            potential,
            st.mesh,
            charge;
            permittivity = cfg.epsilon,
            rtol = cfg.rtol,
            atol = cfg.atol,
        )
        (;
            charge,
            potential,
            field,
            initial = sum(p -> p.initial, packets),
            first_kick = sum(p -> p.first_kick, packets),
            after_kick = sum(p -> p.after_kick, packets),
            after_drift = sum(p -> p.after_drift, packets),
            wall = _tsem_wall_reduce(packets),
        )
    end
end

function _tsem_interval(st, prior, h)
    before, comm = prior.current, st.comm
    duration = _exact_rational(h)
    half = duration / 2
    opening = _tsem_stage(comm, "opening kick and meridian orbit") do
        time, step = _validated_step_clock(before.time, before.step, h)
        motion = deepcopy(before.phase.motion)
        initial = _tse_kinetic(st, motion, before.angular, before.slots)
        first_kick = _tse_kick!(
            st,
            motion,
            _tse_gradient(st.mesh, before.phase.potential),
            half,
            before.slots,
        )
        after_kick = _tse_kinetic(st, motion, before.angular, before.slots)
        wall = _tsem_drift!(st, motion, before.angular, before.slots, duration)
        (; time, step, motion, initial, first_kick, after_kick, wall)
    end
    migrated = _tsem_migrate(st, opening.motion, before.angular, before.slots)
    incoming = _tsem_collect_opening(st) do
        charge = _tsem_local_charge(st, migrated.motion, migrated.slots)
        after_drift = _tse_kinetic(st, migrated.motion, migrated.angular, migrated.slots)
        counts = length.(migrated.slots)
        opening_angular = _tse_angular_momentum(st, before.angular, before.slots)
        closing_angular = _tse_angular_momentum(st, migrated.angular, migrated.slots)
        (;
            charge = _mym_sparse(charge),
            counts,
            after_drift,
            opening_angular,
            closing_angular,
            opening.initial,
            opening.first_kick,
            opening.after_kick,
            opening.wall,
        )
    end
    electric = _tsem_field(st, before.phase, incoming)
    charge = electric.charge
    finishing = _mym_all(comm) do
        (; motion, angular, slots) = migrated
        second_kick =
            _tse_kick!(st, motion, _tse_gradient(st.mesh, electric.potential), half, slots)
        final = _tse_kinetic(st, motion, angular, slots)
        _tse_prepared_velocities(
            st,
            _TSEPhase(motion, electric.potential, charge, electric.field),
            angular,
        )
        (; final, second_kick)
    end
    return _tsem_stage(comm, "completed energy and integer phase") do
        (; initial, after_kick, after_drift, wall) = electric
        final = sum(p -> p.final, finishing)
        ideal = electric.first_kick + sum(p -> p.second_kick, finishing)
        kick_rounding = after_kick - initial + final - after_drift - ideal
        drift_rounding = after_drift - after_kick - wall.rounding
        field_change = electric.field.energy - before.phase.field.energy
        base = _TSEStepReport((
            (initial, before.phase.field.energy),
            (final, electric.field.energy),
            ideal,
            kick_rounding,
            drift_rounding,
            field_change,
            zero(_CompositeQ),
        ))
        report = st.particle_boundary === :specular ? (base = base, specular = wall) : base
        work = map(+, prior.work, _tse_work(report))
        rounding = prior.wall_rounding + wall.rounding
        contacts = Base.checked_add(prior.wall_contacts, wall.contacts)
        sum(base.after) - prior.initial_energy == sum(work) + rounding ||
            throw(ArgumentError("$_TSEM_LABEL completed energy ledger differs"))
        phase = _TSEPhase(migrated.motion, electric.potential, charge, electric.field)
        current = _TSEMFrame(phase, migrated.angular, migrated.slots, opening.time, opening.step)
        _TSEMHistory(current, before, h, prior.initial_energy, work, rounding, contacts, report)
    end
end

function step!(st::DistributedToroidalSolidElectrostaticPIC{T}, dt::Real) where {T}
    return _tsem_lock(st, :step) do
        h = _tsem_stage(st.comm, "represented interval") do
            h = _tah_initial_scalar("$_TSEM_LABEL timestep", dt, T)
            h >= 0 || throw(ArgumentError("$_TSEM_LABEL timestep must be nonnegative"))
            h
        end
        _mym_agree(st.comm, (; dt = h))
        iszero(h) && return st
        next = _tsem_interval(st, st.history, h)
        st.history = next
        return st
    end
end

"""
    toroidal_solid_local_snapshot(st::DistributedToroidalSolidElectrostaticPIC)

Collectively copy each rank's canonical owned rows and its replicated
axisymmetric field. Slots index the original serial population order.
"""
function toroidal_solid_local_snapshot(st::DistributedToroidalSolidElectrostaticPIC)
    return _tsem_lock(st, :snapshot) do
        _tsem_stage(st.comm, "owned snapshot") do
            f = st.history.current
            velocities = _tse_prepared_velocities(st, f.phase, f.angular)
            species = map(eachindex(f.slots)) do k
                q, m = st._factors[k]
                slots = f.slots[k]
                row = f.phase.motion[k]
                id, tag = st.provenance[k]
                v = ntuple(d -> map(point -> point[d], velocities[k]), 3)
                (;
                    x = map(copy, row.x),
                    v,
                    weight = st._weights[k][slots],
                    q,
                    m,
                    id = id[slots],
                    tag = tag[slots],
                    slots = copy(slots),
                    ell = copy(f.angular[k]),
                )
            end
            (;
                st.rank,
                st.ranks,
                ownership = :toroidal_turn_sector,
                f.time,
                f.step,
                species,
                potential = copy(f.phase.potential),
                charge = copy(f.phase.charge),
                field = deepcopy(f.phase.field),
            )
        end
    end
end

function toroidal_solid_diagnostics(st::DistributedToroidalSolidElectrostaticPIC)
    return _tsem_lock(st, :diagnostics) do
        h = st.history
        f = h.current
        contributions = _mym_all(st.comm) do
            kinetic = _tse_kinetic(st, f.phase.motion, f.angular, f.slots)
            angular = _tse_angular_momentum(st, f.angular, f.slots)
            owned_charge = _tsem_inventory_charge(st, f.slots)
            (; kinetic, angular, owned_charge, counts = length.(f.slots))
        end
        _tsem_stage(st.comm, "global diagnostics") do
            q = sum(row -> row.owned_charge, contributions)
            q == sum(f.phase.charge) ||
                throw(ArgumentError("$_TSEM_LABEL diagnostic charge differs"))
            result = (
                time = f.time,
                step = f.step,
                last_dt = h.last_dt,
                ownership = :toroidal_turn_sector,
                counts_by_rank = map(row -> row.counts, contributions),
                charge_by_rank = map(row -> row.owned_charge, contributions),
                charge = q,
                kinetic_energy = sum(row -> row.kinetic, contributions),
                angular_momentum = sum(row -> row.angular, contributions),
                electrostatic_energy = f.phase.field.energy,
                initial_energy = h.initial_energy,
                cumulative_work = NamedTuple{(
                    :ideal_kick,
                    :kick_rounding,
                    :drift_rounding,
                    :field_change,
                )}(
                    h.work,
                ),
                cumulative_energy_change = sum(h.work) + h.wall_rounding,
                field = f.phase.field,
                last_report = h.report,
            )
            if st.particle_boundary === :specular
                result =
                    merge(result, (; h.wall_contacts, cumulative_wall_rounding = h.wall_rounding))
            end
            deepcopy(result)
        end
    end
end

_tsem_checkpoint_rows(f) = (motion = f.phase.motion, angular = f.angular, slots = f.slots)

function _tsem_global_checkpoint(st)
    h = st.history
    sent = _tsem_stage(st.comm, "encode checkpoint endpoints") do
        previous = h.opening === nothing ? nothing : _tsem_checkpoint_rows(h.opening)
        current = _tsem_checkpoint_rows(h.current)
        packets = [UInt8[] for _ = 1:st.ranks]
        packets[1] = _serialize_mpi_payload((; previous, current))
        packets
    end
    incoming = _mpi_alltoallv_bytes(sent, st.comm)
    return _tsem_stage(st.comm, "assemble portable serial checkpoint") do
        st.rank == 0 || return nothing
        packets = map(bytes -> _deserialize_mpi_payload(NamedTuple, bytes), incoming)
        closed = _tsem_merge(st, map(x -> x.current, packets); owned = false)
        current = h.current
        f = current.phase
        motion = _TSEPhase(closed.motion, f.potential, f.charge, f.field)
        opening = if h.opening === nothing
            nothing
        else
            opened = _tsem_merge(st, map(x -> x.previous, packets); owned = false)
            isequal(opened.angular, closed.angular) ||
                throw(ArgumentError("$_TSEM_LABEL latest conserved angular momentum differs"))
            p = h.opening.phase
            _TSEPhase(opened.motion, p.potential, p.charge, p.field)
        end
        specular = st.particle_boundary === :specular
        serial = _tsem_serial_validator(st)
        schema, _ = _tse_checkpoint_policy(serial)
        payload = (
            integrator = :toroidal_solid_electrostatic,
            schema = schema,
            phase = :synchronous_axial_momentum,
            configuration = st.configuration,
            motion = motion,
            opening = opening,
            ell = closed.angular,
            provenance = st.provenance,
            time = current.time,
            step = current.step,
            last_dt = h.last_dt,
            opening_time = h.opening === nothing ? zero(current.time) : h.opening.time,
            initial_energy = h.initial_energy,
            work = h.work,
            report = h.report,
        )
        state = specular ? merge(payload, (; h.wall_rounding, h.wall_contacts)) : payload
        return (; serial, state)
    end
end

function _tsem_serial_validator(st::DistributedToroidalSolidElectrostaticPIC{T}) where {T}
    cfg = st.configuration
    species = map(eachindex(st._factors)) do s
        q, m = st._factors[s]
        p = ParticleSet{3,T}(length(st._weights[s]); q, m)
        copyto!(p.weight, st._weights[s])
        p
    end
    return ToroidalSolidElectrostaticPIC(
        st.mesh,
        species;
        permittivity = cfg.epsilon,
        rtol = cfg.rtol,
        atol = cfg.atol,
        particle_boundary = st.particle_boundary,
        max_wall_contacts = st.max_wall_contacts,
    )
end

function save_checkpoint(path::AbstractString, st::DistributedToroidalSolidElectrostaticPIC)
    return _tsem_lock(st, (:checkpoint, String(path))) do
        checkpoint = _tsem_global_checkpoint(st)
        _tsem_stage(st.comm, "publish portable checkpoint") do
            st.rank == 0 && _save_checkpoint(path, checkpoint.serial, checkpoint.state)
            path
        end
    end
end

function archive_run(
    path::AbstractString,
    st::DistributedToroidalSolidElectrostaticPIC;
    rng_seed::Integer = 0,
    normalization::AbstractString = "coherent electrostatic; regular toroidal chart, Cartesian velocity",
    rank_layout::AbstractString = "toroidal turn sectors, $(st.ranks) ranks",
    boundary_desc::AbstractString = st.particle_boundary === :specular ?
                                    "grounded toroidal polygon; stationary specular facets" :
                                    "grounded toroidal polygon; reject outward particle flights",
    kwargs...,
)
    args = (; rng_seed, normalization, rank_layout, boundary_desc, kwargs...)
    return _tsem_lock(st, (:archive, String(path), args)) do
        checkpoint = _tsem_global_checkpoint(st)
        _tsem_stage(st.comm, "publish portable archive") do
            st.rank == 0 && _archive_run(path, checkpoint.serial, checkpoint.state; args...)
            path
        end
    end
end

function _tsem_load!(st, path, archive)
    return _tsem_lock(st, (:restore, String(path), archive)) do
        saved = _mym_reference(st.comm) do
            payload = archive ? load_run(path).state : deserialize(path)
            _validate_checkpoint_state(payload, _tsem_serial_validator(st))
            payload
        end
        history, provenance = _tsem_stage(st.comm, "repartition portable endpoints") do
            _tsem_partition(saved, st.rank, st.ranks), _tsem_provenance(saved.provenance)
        end
        st.history, st.provenance = history, provenance::Vector{_TSEMProvenance}
        st
    end
end

load_checkpoint!(st::DistributedToroidalSolidElectrostaticPIC, path::AbstractString) =
    _tsem_load!(st, path, false)
load_archive!(st::DistributedToroidalSolidElectrostaticPIC, path::AbstractString) =
    _tsem_load!(st, path, true)
