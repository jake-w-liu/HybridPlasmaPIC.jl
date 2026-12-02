const _MIXED_PIC_CHECKPOINT_LABEL = "Mixed Hall PIC"
const _MIXED_PIC_CHECKPOINT = "$_MIXED_PIC_CHECKPOINT_LABEL checkpoint"
const _MIXED_PIC_MANIFEST = "pencil_mixed_hall_pic_manifest.ser"
const _MIXED_PIC_GENERATION = "_pencil_mixed_hall_pic_"
const _MixedPICCheckpointLedger = Union{
    HybridPlasmaPIC._OpenHallExchange,HybridPlasmaPIC._OpenHallFieldLedger,
    HybridPlasmaPIC._OpenHallThermalLedger,HybridPlasmaPIC._OpenHallConductionLedger,
}

function _mixed_pic_checkpoint_config(sim::_DistributedMixedHallPIC)
    op, work, physics = sim.op, sim.work, sim.physics
    T = eltype(op.L)
    _mixed_pencil_storage(op)
    _pencil_particle_layout_storage(sim.layout, op)
    PencilArrays.permutation(PencilArrays.pencil(op.physical)) isa PencilArrays.NoPermutation ||
        throw(ArgumentError("mixed Hall checkpoint requires physical pencils in logical order"))
    work.sat.hall.op === op ||
        throw(ArgumentError("mixed Hall checkpoint workspace belongs to a different operator"))
    all(HybridPlasmaPIC._particle_stored_zero, (physics.η, physics.ηH, physics.de2)) ||
        throw(ArgumentError("mixed Hall checkpoint requires original η=ηH=de2=0"))
    electron, thermal = physics.closure, work.thermal
    closure = if thermal === nothing
        electron isa HybridPlasmaPIC.IsothermalElectrons{T} ||
            throw(ArgumentError("mixed Hall checkpoint requires grid-precision isothermal electrons"))
        temperature = HybridPlasmaPIC._require_finite_nonnegative_real("Te", electron.Te, T)
        (; law = :isothermal, temperature)
    else
        electron isa HybridPlasmaPIC.EvolvingElectrons{T} ||
            throw(ArgumentError("mixed Hall checkpoint requires grid-precision evolving electrons"))
        inflow = _mixed_pencil_inflow_pressure(thermal.faces, T)
        bath = HybridPlasmaPIC._open_hall_bath_faces(thermal.bath_faces, T)
        conductivity = thermal.conduction === nothing ? nothing : thermal.conduction.conductivity
        isequal(bath, thermal.bath_faces) &&
            isequal(conductivity, _mixed_pencil_conductivity(op, conductivity)) ||
            throw(ArgumentError("mixed Hall checkpoint requires canonical thermal controls"))
        (; law = :evolving, gamma = electron.γ, inflow, bath, conductivity)
    end
    targets, speeds = HybridPlasmaPIC._open_hall_sat_parameters(T, work.sat.targets, work.sat.speeds)
    controls = HybridPlasmaPIC._mixed_projection_controls(T, sim.settings...)
    floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
    species = sim.state[].species
    foreach(HybridPlasmaPIC._validated_boris_factor, species)
    return (
        schema = 1, model = :pencil_mixed_hall_pic,
        phase_policy = :projected_integer_fields_absorbing_boris_then_drift,
        geometry = (T = T, n = op.n, L = op.L, dx = op.dx, owned = Tuple(sim.layout.by_rank)),
        physics = (; closure, floor, targets, speeds, controls),
        species = Tuple((ps.q, ps.m) for ps in species),
    )
end

function _mixed_pic_checkpoint_keys(record, required)
    HybridPlasmaPIC._validate_checkpoint_container(record, required)
    length(keys(record)) == length(required) ||
        throw(ArgumentError("mixed Hall checkpoint contains unsupported fields"))
    return nothing
end

# Convert exact records to value-comparable wire data for MPI agreement.
_mixed_pic_checkpoint_wire(x) = x
_mixed_pic_checkpoint_wire(x::Union{Tuple,NamedTuple,Vector}) = map(_mixed_pic_checkpoint_wire, x)
function _mixed_pic_checkpoint_wire(x::_MixedPICCheckpointLedger)
    S = typeof(x)
    return NamedTuple{fieldnames(S)}(ntuple(i -> getfield(x, i), fieldcount(S)))
end

function _mixed_pic_checkpoint_ledger(::Type{S}, record) where {S<:_MixedPICCheckpointLedger}
    names = fieldnames(S)
    _mixed_pic_checkpoint_keys(record, names)
    values = map(name -> getproperty(record, name), names)
    all(i -> typeof(values[i]) === fieldtype(S, i), eachindex(values)) ||
        throw(ArgumentError("mixed Hall checkpoint exact ledger types differ from the schema"))
    HybridPlasmaPIC._open_hall_finite_scalars(values)
    return S(values...)
end

function _mixed_pic_checkpoint_exchange(record)
    S = HybridPlasmaPIC._OpenHallExchange
    a = _mixed_pic_checkpoint_ledger(S, record)
    # Stored marker charge is signed; the serial exchange validator expects
    # nonnegative ion charge. Its other inventory bounds also apply here.
    HybridPlasmaPIC._open_hall_exchange_valid(S(a.count, a.mass, abs(a.charge), a.momentum, a.kinetic))
    !iszero(a.mass) || iszero(a.charge) ||
        throw(ArgumentError("mixed Hall checkpoint zero-mass exchange carries charge"))
    return a
end

function _mixed_pic_checkpoint_thermal(data, sim, h)
    work = sim.work.thermal
    names = (:energy_before, :energy_after, :ledger)
    work.conduction === nothing || (names = (names..., :conduction))
    bath_faces = work.bath_faces
    bath_faces === nothing || (names = (names..., :boundary_heat))
    _mixed_pic_checkpoint_keys(data, names)
    Q = Rational{BigInt}
    before, after = data.energy_before, data.energy_after
    before isa Q && after isa Q && 0 < before && 0 < after ||
        throw(ArgumentError("mixed Hall checkpoint needs positive exact electron energies"))
    ledger = _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallThermalLedger, data.ledger)
    staged = (; energy_before = before, energy_after = after, ledger)
    if work.conduction !== nothing
        conduction = _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallConductionLedger, data.conduction)
        conduction.ideal_entropy >= 0 && (
            !iszero(conduction.ideal_entropy) ||
            (iszero(conduction.represented_entropy) && iszero(conduction.energy_defect))
        ) || throw(ArgumentError("mixed Hall checkpoint conduction balance is inconsistent"))
        staged = merge(staged, (; conduction))
    end
    bath = if bath_faces === nothing
        nothing
    else
        heat = data.boundary_heat
        has_robin = _mixed_pencil_robin(bath_faces)
        names = (:ideal_outward, :represented_inward, :storage_defect)
        if has_robin
            names = (names..., :ideal_inward, :ideal_removed, :ideal_joint_entropy, :represented_joint_entropy)
        end
        _mixed_pic_checkpoint_keys(heat, names)
        outward, represented, defect = heat.ideal_outward, heat.represented_inward, heat.storage_defect
        all(a -> a isa NTuple{2,Q}, (outward, represented, defect)) ||
            throw(ArgumentError("mixed Hall checkpoint boundary work must be exact scalar pairs"))
        z = zero(Q)
        incoming = has_robin ? heat.ideal_inward : map(x -> max(z, -x), outward)
        removed = has_robin ? heat.ideal_removed : map(x -> max(z, x), outward)
        ideal = has_robin ? heat.ideal_joint_entropy : z
        stored = has_robin ? heat.represented_joint_entropy : z
        incoming isa NTuple{2,Q} && removed isa NTuple{2,Q} && ideal isa Q && stored isa Q ||
            throw(ArgumentError("mixed Hall checkpoint boundary heat record has invalid types"))
        HybridPlasmaPIC._open_hall_finite_scalars((outward, represented, defect, incoming, removed, ideal, stored))
        outward == map(-, removed, incoming) && defect == map(+, outward, represented) ||
            throw(ArgumentError("mixed Hall checkpoint boundary heat identities are inconsistent"))
        staged = merge(staged, (boundary_heat = heat,))
        decoded = HybridPlasmaPIC._OpenHallBathLedger(incoming, removed, represented, ideal, stored)
        _mixed_pencil_validate_heat_ledger(decoded, bath_faces, h, sim.op)
    end
    HybridPlasmaPIC._open_hall_finite_scalars((before, after))
    HybridPlasmaPIC._open_hall_thermal_ledger_valid(ledger, bath)
    after - before == ledger.delta_energy ||
        throw(ArgumentError("mixed Hall checkpoint electron energy change differs from its ledger"))
    return staged
end

function _mixed_pic_checkpoint_field(data, sim, time)
    names = (:dt, :magnetic_energy_before, :magnetic_energy_after, :field, :faces)
    active_thermal = sim.work.thermal !== nothing
    active_thermal && (names = (names..., :thermal))
    _mixed_pic_checkpoint_keys(data, names)
    h = data.dt
    h isa typeof(time) && isfinite(h) && 0 < h <= time ||
        throw(ArgumentError("mixed Hall checkpoint needs a positive grid-precision step duration"))
    HybridPlasmaPIC._require_resolved_dt("mixed Hall checkpoint", h)
    Q = Rational{BigInt}
    before, after = data.magnetic_energy_before, data.magnetic_energy_after
    before isa Q && after isa Q && before >= 0 && after >= 0 ||
        throw(ArgumentError("mixed Hall checkpoint needs nonnegative exact magnetic energies"))
    ledger = _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallFieldLedger, data.field)
    HybridPlasmaPIC._open_hall_field_ledger_valid(ledger)
    faces = data.faces
    _mixed_pic_checkpoint_keys(faces, (
        :outward_poynting, :ideal_sat_work, :sat_work, :sat_rounding_work, :assembly_work,
    ))
    all(x -> x isa NTuple{2,Q}, values(faces)) ||
        throw(ArgumentError("mixed Hall checkpoint magnetic face balances must be exact scalar pairs"))
    HybridPlasmaPIC._open_hall_finite_scalars((before, after, values(faces)))
    after - before == ledger.delta_magnetic &&
        sum(faces.outward_poynting) == ledger.outward_poynting &&
        sum(faces.sat_work) == ledger.sat_work && sum(faces.assembly_work) == ledger.assembly_work &&
        map(-, faces.sat_work, faces.ideal_sat_work) == faces.sat_rounding_work ||
        throw(ArgumentError("mixed Hall checkpoint magnetic face work differs from its ledger"))
    for side in eachindex(sim.work.sat.speeds)
        if iszero(sim.work.sat.speeds[side])
            all(iszero, (faces.ideal_sat_work[side], faces.sat_work[side], faces.assembly_work[side])) ||
                throw(ArgumentError("mixed Hall checkpoint reports SAT work on a disabled face"))
        end
    end
    staged = merge(data, (field = ledger,))
    return active_thermal ? merge(staged, (thermal = _mixed_pic_checkpoint_thermal(data.thermal, sim, h),)) : staged
end

function _mixed_pic_checkpoint_phase(record, sim, species)
    _mixed_pic_checkpoint_keys(record, (:time, :step, :totals, :report))
    T = eltype(sim.op.L)
    HybridPlasmaPIC._validate_checkpoint_clock_state(record, T)
    time, step = record.time, record.step
    totals = _mixed_pic_checkpoint_exchange(record.totals)
    if iszero(step)
        isequal(time, zero(T)) && record.report === nothing ||
            throw(ArgumentError("mixed Hall checkpoint step zero must have zero time and no report"))
        return (; time, step, totals, report = nothing)
    end
    data = record.report
    _mixed_pic_checkpoint_keys(data, (
        :field, :exits, :ion_before, :ion_after, :ion_energy_change, :ion_energy_lost,
        :kick_energy, :kick_work, :kick_momentum, :kick_defect,
    ))
    field = _mixed_pic_checkpoint_field(data.field, sim, time)
    data.exits isa Vector && length(data.exits) == Base.checked_mul(2, length(species)) ||
        throw(ArgumentError("mixed Hall checkpoint needs one exit total per species and face"))
    exits = HybridPlasmaPIC._OpenHallExchange[_mixed_pic_checkpoint_exchange(row) for row in data.exits]
    exact = HybridPlasmaPIC._exact_rational
    for (i, (q, m)) in enumerate(species), side = 1:2
        event = exits[2 * (i - 1) + side]
        event.charge * exact(m) == event.mass * exact(q) ||
            throw(ArgumentError("mixed Hall checkpoint exit charge and mass differ from species factors"))
    end
    before = _mixed_pic_checkpoint_exchange(data.ion_before)
    after = _mixed_pic_checkpoint_exchange(data.ion_after)
    Q = Rational{BigInt}
    energy = (data.ion_energy_change, data.ion_energy_lost, data.kick_energy, data.kick_work, data.kick_defect)
    all(x -> x isa Q, energy) && data.kick_momentum isa NTuple{3,Q} ||
        throw(ArgumentError("mixed Hall checkpoint ion work must use exact scalar records"))
    HybridPlasmaPIC._open_hall_finite_scalars((energy, data.kick_momentum))
    add = HybridPlasmaPIC._open_hall_exchange_add
    lost = foldl(add, exits; init = HybridPlasmaPIC._OpenHallExchange())
    accounted = add(after, lost)
    HybridPlasmaPIC._open_hall_exchange_equal(after, totals) &&
        accounted.count == before.count && accounted.mass == before.mass && accounted.charge == before.charge &&
        accounted.kinetic == before.kinetic + data.kick_energy &&
        accounted.momentum == map(+, before.momentum, data.kick_momentum) &&
        after.kinetic - before.kinetic == data.ion_energy_change && lost.kinetic == data.ion_energy_lost &&
        data.kick_energy - data.kick_work == data.kick_defect ||
        throw(ArgumentError("mixed Hall checkpoint ion inventory and work do not close"))
    report = merge(data, (field = field, exits = exits, ion_before = before, ion_after = after))
    return (; time, step, totals, report)
end

function _mixed_pic_checkpoint_agreement(sim, dir, repartition)
    return _agree_configuration(sim.op.comm, _MIXED_PIC_CHECKPOINT) do
        dir isa AbstractString && !isempty(dir) ||
            throw(ArgumentError("mixed Hall checkpoint directory must be a nonempty string"))
        repartition === false ||
            throw(ArgumentError("mixed Hall PIC checkpoint requires matching physical pencils"))
        String(dir), _mixed_pic_checkpoint_config(sim)
    end
end

function _mixed_pic_manifest(path, configuration)
    !islink(path) && isfile(path) ||
        throw(ArgumentError("mixed Hall checkpoint manifest must be an ordinary file"))
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _mixed_pic_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 && envelope.model === :pencil_mixed_hall_pic_manifest &&
        envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("unsupported mixed Hall checkpoint manifest envelope"))
    sha = _pencil_checkpoint_digest(envelope.sha256, _MIXED_PIC_CHECKPOINT)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == sha ||
        throw(ArgumentError("mixed Hall checkpoint manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    _mixed_pic_checkpoint_keys(record, (:configuration, :phase, :generation, :rank_files, :rank_sha256))
    typeof(record.configuration) === typeof(configuration) && isequal(record.configuration, configuration) ||
        throw(ArgumentError("mixed Hall checkpoint configuration differs from the destination"))
    record.generation isa String ||
        throw(ArgumentError("mixed Hall checkpoint generation must be a string"))
    _pencil_checkpoint_generation_name(record.generation, _MIXED_PIC_GENERATION, _MIXED_PIC_CHECKPOINT_LABEL)
    files = ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, length(configuration.geometry.owned))
    isequal(record.rank_files, files) ||
        throw(ArgumentError("mixed Hall checkpoint uses unexpected rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == length(files) ||
        throw(ArgumentError("mixed Hall checkpoint requires one checksum per rank"))
    for digest in record.rank_sha256
        _pencil_checkpoint_digest(digest, _MIXED_PIC_CHECKPOINT)
    end
    return record
end

function _mixed_pic_manifest_envelope(manifest)
    payload = HybridPlasmaPIC._serialize_mpi_payload(manifest)
    HybridPlasmaPIC._check_mpi_count(length(payload), "mixed Hall checkpoint manifest")
    return (
        schema = 1, model = :pencil_mixed_hall_pic_manifest, payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

function _mixed_pic_checkpoint_local_fields(B, pe, sim)
    op = sim.op
    T, D = eltype(op.L), length(op.n)
    B isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("mixed Hall checkpoint needs three ordinary magnetic arrays"))
    if sim.work.thermal === nothing
        pe === nothing || throw(ArgumentError("isothermal mixed Hall checkpoint must derive pressure"))
    else
        pe isa Array{T,D} && all(>(zero(T)), pe) ||
            throw(ArgumentError("mixed Hall checkpoint needs strictly positive stored electron pressure"))
    end
    arrays = pe === nothing ? B : (B..., pe)
    for a in arrays
        size(a) == size(parent(op.stage[1])) ||
            throw(DimensionMismatch("mixed Hall checkpoint array does not match the local pencil"))
        HybridPlasmaPIC._mixed_finite(a, "mixed Hall checkpoint field")
    end
    for x in (1, op.n[1])
        all(HybridPlasmaPIC._particle_stored_zero, selectdim(B[1], 1, x)) ||
            throw(ArgumentError("mixed Hall checkpoint magnetic field has nonzero normal face values"))
    end
    return arrays
end

function _mixed_pic_checkpoint_rank(state, manifest, sim)
    _mixed_pic_checkpoint_keys(
        state, (:schema, :generation, :rank, :owned, :time, :step, :B, :pressure, :species),
    )
    rank, phase = sim.layout.rank, manifest.phase
    state.schema === 1 && isequal(state.generation, manifest.generation) &&
        state.rank === rank && isequal(state.owned, sim.layout.by_rank[rank]) &&
        isequal(state.time, phase.time) && state.step === phase.step ||
        throw(ArgumentError("mixed Hall checkpoint rank, layout or phase differs from the manifest"))
    arrays = _mixed_pic_checkpoint_local_fields(state.B, state.pressure, sim)
    scalars = manifest.configuration.species
    state.species isa Vector && length(state.species) == length(scalars) ||
        throw(ArgumentError("mixed Hall checkpoint population order differs from the configuration"))
    T, D = eltype(sim.op.L), length(sim.op.n)
    P = HybridPlasmaPIC._ElectrostaticHostParticle{D,T}
    particles = P[]
    for (row, qm) in zip(state.species, scalars)
        _mixed_pic_checkpoint_keys(row, (:x, :v, :weight, :id, :tag, :q, :m))
        ps = HybridPlasmaPIC._checkpoint_species(row, Val(D), T)
        ps isa P && isequal((ps.q, ps.m), qm) ||
            throw(ArgumentError("mixed Hall checkpoint requires ordinary populations with exact q/m"))
        _pencil_pic_population(ps)
        push!(particles, ps)
    end
    _pencil_owned_particles(particles, sim.op, sim.layout)
    particle_arrays = Tuple(a for ps in particles for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    HybridPlasmaPIC._mixed_noalias((arrays..., particle_arrays...), _MIXED_PIC_CHECKPOINT)
    return particles
end

function _mixed_pic_checkpoint_verify(phase, B, pe, species, sim)
    op, report = sim.op, phase.report
    totals = _mixed_pencil_pic_totals(species, op)
    if report === nothing
        HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PIC_CHECKPOINT, "initial particle inventory") do
            HybridPlasmaPIC._open_hall_exchange_equal(phase.totals, totals) ||
                throw(ArgumentError("mixed Hall checkpoint particle inventory differs from its exact total"))
        end
        return nothing
    end
    z = zero(Rational{BigInt})
    energy = _pencil_exact_sum(
        op.comm, _MIXED_PIC_CHECKPOINT, "owned checkpoint energies", "global checkpoint energies",
        (z, z), (a, b) -> map(+, a, b),
    ) do
        magnetic = prod(HybridPlasmaPIC._exact_rational, op.dx) * HybridPlasmaPIC._mixed_qdot(B, B, op) / 2
        thermal = pe === nothing ? z :
                  HybridPlasmaPIC._open_hall_electron_internal(op, sim.physics.closure.γ, pe)
        return magnetic, thermal
    end
    HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PIC_CHECKPOINT, "final checkpoint balances") do
        HybridPlasmaPIC._open_hall_exchange_equal(phase.totals, totals) ||
            throw(ArgumentError("mixed Hall checkpoint particle inventory differs from its exact total"))
        energy[1] == report.field.magnetic_energy_after ||
            throw(ArgumentError("mixed Hall checkpoint magnetic energy differs from its last report"))
        pe === nothing || energy[2] == report.field.thermal.energy_after ||
            throw(ArgumentError("mixed Hall checkpoint electron energy differs from its last report"))
    end
    return nothing
end

_mixed_pic_checkpoint_generation(dir, generation) =
    _pencil_checkpoint_generation_path(dir, generation, _MIXED_PIC_GENERATION, _MIXED_PIC_CHECKPOINT_LABEL)

_mixed_pic_checkpoint_cleanup(dir, generation, nranks) =
    _pencil_checkpoint_remove_generation(dir, generation, nranks, _MIXED_PIC_GENERATION, _MIXED_PIC_CHECKPOINT_LABEL)

_mixed_pic_checkpoint_terminal(err) =
    err isa Union{InterruptException,OutOfMemoryError,StackOverflowError,MPI.MPIError}

"""
    save_mpi_checkpoint(dir, sim::_DistributedMixedHallPIC) -> manifest_path

Collectively save the accepted rank-owned magnetic field, evolved pressure,
complete ordered particle records, clock, and exact last work and exit report
with the ion inventory. Each rank file closes before the checksummed manifest
publishes the new generation. Requires shared storage and exclusive access.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, sim::_DistributedMixedHallPIC)
    op, state = sim.op, sim.state[]
    comm, context = op.comm, _MIXED_PIC_CHECKPOINT
    rank, nranks = sim.layout.rank, length(sim.layout.by_rank)
    raw_dir, configuration = _mixed_pic_checkpoint_agreement(sim, dir, false)
    phase = first(_agree_configuration(comm, context) do
        wire = (
            time = state.time, step = state.step, totals = _mixed_pic_checkpoint_wire(state.totals),
            report = _mixed_pic_checkpoint_wire(state.report),
        )
        (wire,)
    end)
    snapshot, decoded_phase = HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
        f = state.fields
        _mixed_pencil_preflight(op, (), (f.B..., f.E..., f.J..., f.pe, f.n, f.ui...))
        all(>=(configuration.physics.floor), parent(f.n)) ||
            throw(ArgumentError("mixed Hall checkpoint accepted density is below nfloor"))
        B = map(a -> copy(parent(a)), f.B)
        pe = sim.work.thermal === nothing ? nothing : copy(parent(f.pe))
        _mixed_pic_checkpoint_local_fields(B, pe, sim)
        foreach(_pencil_pic_population, state.species)
        HybridPlasmaPIC._require_independent_hybrid_species(state.species)
        _pencil_owned_particles(state.species, op, sim.layout)
        snapshot = (
            schema = 1, rank = rank, owned = sim.layout.by_rank[rank],
            time = state.time, step = state.step, B = B, pressure = pe,
            species = deepcopy(map(HybridPlasmaPIC._checkpoint_particle_state, state.species)),
        )
        return snapshot, _mixed_pic_checkpoint_phase(phase, sim, configuration.species)
    end
    _mixed_pic_checkpoint_verify(decoded_phase, snapshot.B, snapshot.pressure, state.species, sim)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "root directory setup") do
        rank == 1 && mkpath(raw_dir)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest_path = joinpath(directory, _MIXED_PIC_MANIFEST)
    previous, owned_generation = HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
        rank == 1 || return (nothing, "")
        previous = if ispath(manifest_path) || islink(manifest_path)
            saved = _mixed_pic_manifest(manifest_path, configuration)
            _mixed_pic_checkpoint_phase(saved.phase, sim, configuration.species)
            location = _mixed_pic_checkpoint_generation(directory, saved.generation)
            for (file, digest) in zip(saved.rank_files, saved.rank_sha256)
                _pencil_checkpoint_file_digest(joinpath(location, file), context) == digest ||
                    throw(ArgumentError("superseded mixed Hall checkpoint rank checksum mismatch"))
            end
            saved
        else
            nothing
        end
        return previous, basename(mktempdir(directory; prefix = _MIXED_PIC_GENERATION, cleanup = false))
    end
    published = false
    try
        generation = _pencil_checkpoint_broadcast_generation(
            owned_generation, comm, rank - 1, _MIXED_PIC_GENERATION, _MIXED_PIC_CHECKPOINT_LABEL,
        )
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank snapshot write") do
            location = _mixed_pic_checkpoint_generation(directory, generation)
            path = joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank))
            !ispath(path) && !islink(path) ||
                throw(ArgumentError("new mixed Hall checkpoint rank file already exists"))
            HybridPlasmaPIC._atomic_serialize(path, merge(snapshot, (; generation)))
        end
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "manifest publication") do
            rank == 1 || return nothing
            location = _mixed_pic_checkpoint_generation(directory, generation)
            files = ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, nranks)
            digests = map(file -> _pencil_checkpoint_file_digest(joinpath(location, file), context), files)
            manifest = (
                configuration = configuration, phase = phase, generation = generation,
                rank_files = files, rank_sha256 = digests,
            )
            !islink(manifest_path) || throw(ArgumentError("mixed Hall checkpoint manifest must be an ordinary file"))
            HybridPlasmaPIC._atomic_serialize(manifest_path, _mixed_pic_manifest_envelope(manifest))
            published = true
            return nothing
        end
    catch original
        _mixed_pic_checkpoint_terminal(original) && rethrow()
        failure = CapturedException(original, catch_backtrace())
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 1 && !published && _mixed_pic_checkpoint_cleanup(directory, owned_generation, nranks)
            end
        catch cleanup_error
            _mixed_pic_checkpoint_terminal(cleanup_error) && rethrow()
            throw(CompositeException([failure, CapturedException(cleanup_error, catch_backtrace())]))
        end
        rethrow()
    end
    try
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded generation cleanup") do
            rank == 1 && previous !== nothing && _mixed_pic_checkpoint_cleanup(directory, previous.generation, nranks)
        end
    catch cleanup_error
        _mixed_pic_checkpoint_terminal(cleanup_error) && rethrow()
        throw(CompositeException([
            ErrorException("mixed Hall checkpoint was published, but superseded-file cleanup failed"),
            CapturedException(cleanup_error, catch_backtrace()),
        ]))
    end
    return manifest_path
end

"""
    load_mpi_checkpoint!(sim::_DistributedMixedHallPIC, dir; repartition=false) -> sim

Restore into an existing simulation with matching physical pencils and
controls. Stored magnetic fields and evolved pressure are copied unchanged.
Owned ion moments, the Ohm field, current and isothermal pressure are rebuilt
before the complete replacement state publishes on every rank.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(sim::_DistributedMixedHallPIC, dir; repartition = false)
    op = sim.op
    comm, context = op.comm, _MIXED_PIC_CHECKPOINT
    raw_dir, configuration = _mixed_pic_checkpoint_agreement(sim, dir, repartition)
    manifest, location = _agree_configuration(comm, context) do
        directory = realpath(raw_dir)
        record = _mixed_pic_manifest(joinpath(directory, _MIXED_PIC_MANIFEST), configuration)
        record, _mixed_pic_checkpoint_generation(directory, record.generation)
    end
    saved, particles, phase = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore validation") do
        rank = sim.layout.rank
        file = joinpath(location, manifest.rank_files[rank])
        phase = _mixed_pic_checkpoint_phase(manifest.phase, sim, configuration.species)
        saved = _pencil_checkpoint_rank_state(file, manifest.rank_sha256[rank], context)
        particles = _mixed_pic_checkpoint_rank(saved, manifest, sim)
        return saved, particles, phase
    end
    _mixed_pic_checkpoint_verify(phase, saved.B, saved.pressure, particles, sim)
    B, pe = HybridPlasmaPIC._mpi_collective_stage(comm, context, "detached field preparation") do
        function owned(a)
            field = HybridPlasmaPIC.distributed_field(op)
            copyto!(parent(field), a)
            return field
        end
        return map(owned, saved.B), saved.pressure === nothing ? nothing : owned(saved.pressure)
    end
    moments = _mixed_pencil_pic_moments(op, particles, sim.layout, configuration.physics.floor)
    fields = _mixed_pencil_pic_fields(B, moments, sim.physics, op, sim.work, pe)
    prepared = HybridPlasmaPIC._mpi_collective_stage(comm, context, "restore publication preflight") do
        candidate = _MixedPencilPICState(phase.time, phase.step, fields, particles, phase.totals, phase.report)
        candidate isa typeof(sim.state[]) ||
            throw(ArgumentError("mixed Hall checkpoint prepared state storage differs from the destination"))
        return candidate
    end
    sim.state[] = prepared
    return sim
end
