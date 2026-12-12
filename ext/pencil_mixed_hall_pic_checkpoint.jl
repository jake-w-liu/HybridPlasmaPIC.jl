const _MIXED_PIC_CHECKPOINT_LABEL = "Mixed Hall PIC"
const _MIXED_PIC_CHECKPOINT = "$_MIXED_PIC_CHECKPOINT_LABEL checkpoint"
const _MIXED_PIC_MANIFEST = "pencil_mixed_hall_pic_manifest.ser"
const _MIXED_PIC_GENERATION = "_pencil_mixed_hall_pic_"
const _MixedPICCheckpointLedger = Union{
    HybridPlasmaPIC._OpenHallExchange,
    HybridPlasmaPIC._OpenHallFieldLedger,
    HybridPlasmaPIC._OpenHallThermalLedger,
    HybridPlasmaPIC._OpenHallConductionLedger,
    HybridPlasmaPIC._OpenHallBathLedger,
    HybridPlasmaPIC._OpenHallThermostatLedger,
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
        electron isa HybridPlasmaPIC.IsothermalElectrons{T} || throw(
            ArgumentError("mixed Hall checkpoint requires grid-precision isothermal electrons"),
        )
        temperature = HybridPlasmaPIC._require_finite_nonnegative_real("Te", electron.Te, T)
        (; law = :isothermal, temperature)
    else
        electron isa HybridPlasmaPIC.EvolvingElectrons{T} || throw(
            ArgumentError("mixed Hall checkpoint requires grid-precision evolving electrons"),
        )
        inflow = _mixed_pencil_inflow_pressure(thermal.faces, T)
        bath = HybridPlasmaPIC._open_hall_bath_faces(
            thermal.bath_faces,
            T;
            allow_affine = true,
            allow_finite = true,
        )
        conductivity =
            thermal.conduction === nothing ? nothing : thermal.conduction.conductivity
        isequal(bath, thermal.bath_faces) &&
            isequal(conductivity, _mixed_pencil_conductivity(op, conductivity)) ||
            throw(ArgumentError("mixed Hall checkpoint requires canonical thermal controls"))
        thermostat = _mixed_pencil_thermostat_config(thermal.thermostat)
        key = _mixed_pencil_thermostat_key(thermal.thermostat, op)
        config = (; law = :evolving, gamma = electron.γ, inflow, bath, conductivity)
        if thermostat !== nothing
            canonical = HybridPlasmaPIC._open_hall_thermostat_parameters(T, op.n, thermostat)
            isequal(canonical, thermostat) &&
                key == _mixed_pencil_thermostat_digest(thermostat) || throw(
                ArgumentError(
                    "mixed Hall checkpoint thermostat profile differs from its agreed inputs",
                ),
            )
            config = merge(config, (; thermostat))
        end
        config
    end
    targets, speeds =
        HybridPlasmaPIC._open_hall_sat_parameters(T, work.sat.targets, work.sat.speeds)
    controls = HybridPlasmaPIC._mixed_projection_controls(T, sim.settings...)
    floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
    species = sim.state[].species
    foreach(HybridPlasmaPIC._validated_boris_factor, species)
    aligned = thermal !== nothing && closure.conductivity isa NamedTuple
    tsc = sim.shape isa HybridPlasmaPIC.TSC
    offset = tsc ? 4 : 0
    base = (
        schema = offset + (aligned ? 3 : 1),
        model = :pencil_mixed_hall_pic,
        phase_policy = aligned ?
                       :projected_integer_fields_spitzer_heat_absorbing_boris_then_drift :
                       :projected_integer_fields_absorbing_boris_then_drift,
        geometry = (T = T, n = op.n, L = op.L, dx = op.dx, owned = Tuple(sim.layout.by_rank)),
        physics = (; closure, floor, targets, speeds, controls),
        species = Tuple((ps.q, ps.m) for ps in species),
    )
    if tsc
        base = merge(base, (shape = :tsc, shape_policy = :canonical_mixed_folded_x_tensor_tsc_v1))
    end
    if sim.reservoir !== nothing
        base = merge(
            base,
            (
                schema = offset + (aligned ? 4 : 2),
                phase_policy = aligned ?
                               :projected_integer_fields_spitzer_heat_reservoir_boris_then_drift :
                               :projected_integer_fields_reservoir_boris_then_drift,
                reservoir = sim.reservoir,
            ),
        )
    end
    if _mixed_pencil_affine_heat(thermal)
        base = merge(
            base,
            (schema = base.schema + 8, heat_policy = :affine_prescribed_source_time_rk4_v1),
        )
    end
    reservoir = sim.reservoir
    if reservoir !== nothing && _mixed_pencil_profiled_reservoir(reservoir)
        # Legacy reservoir schemas are the even entries in 2 through 16.
        base = merge(base, (schema = 16 + div(base.schema, 2),))
    end
    if thermal !== nothing && _mixed_pencil_relaxing_bath(thermal.bath_faces)
        base = merge(
            base,
            (schema = base.schema + 24, heat_policy = :relaxing_robin_source_time_rk4_v1),
        )
    end
    if aligned && haskey(closure.conductivity, :alpha)
        base = merge(
            base,
            (
                schema = base.schema + 96,
                conduction_policy = :insulated_limited_spitzer_entropy_edges_v1,
            ),
        )
    end
    if thermal !== nothing && _mixed_pencil_finite_bath(thermal.bath_faces)
        base = merge(
            base,
            (
                schema = base.schema + 192,
                finite_bath_policy = :finite_capacity_robin_sbp_face_rk4_v1,
            ),
        )
    end
    if _mixed_pencil_has_thermostat(thermal)
        base = merge(
            base,
            (
                schema = base.schema + 512,
                thermostat_policy = :volumetric_temperature_relaxation_sbp_rk4_v1,
            ),
        )
    end
    if sim.ion_boundary !== nothing
        policy = sim.ion_boundary
        offset = if policy isa HybridPlasmaPIC._OpenHallSheathIonBoundary
            17408 # The specular-face layout plus the sheath policy offset.
        elseif policy isa HybridPlasmaPIC._OpenHallPartialIonBoundary
            5120
        else
            1024
        end
        base = merge(
            base,
            (
                schema = base.schema + offset,
                phase_policy = :projected_integer_fields_fixed_ion_face_boris_then_drift,
                ion_boundary = policy,
                ion_wall_policy = HybridPlasmaPIC._open_hall_ion_wall_policy(policy),
            ),
        )
    end
    if sim.shape isa HybridPlasmaPIC.PCS
        # Apply after compressing profiled reservoir layouts. All legacy
        # policies, including the controller, fit below this offset.
        base = merge(
            base,
            (
                schema = base.schema + 2048,
                shape = :pcs,
                shape_policy = :canonical_mixed_folded_x_tensor_pcs_v1,
            ),
        )
    end
    controller = sim.controller
    controller === nothing && return base
    # The controller adds 48 in both the unsaturated and saturated ranges.
    return merge(
        base,
        (
            schema = base.schema + 48,
            controller = controller,
            controller_policy = :native_step_doubling_projected_rk4_v1,
        ),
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

# The nested exchange contains BigInts. Compare numeric fields across
# ranks, then reconstruct the typed wall rows before verifying the balance.
function _mixed_pic_checkpoint_wire(row::HybridPlasmaPIC._OpenHallPartialIonWall)
    return (
        reflection = row.reflection,
        absorbed = _mixed_pic_checkpoint_wire(row.absorbed),
        incident_mass = row.incident_mass,
        absolute_mass_rounding = row.absolute_mass_rounding,
        depletions = row.depletions,
    )
end

function _mixed_pic_partial_wall(record)
    S = HybridPlasmaPIC._OpenHallPartialIonWall
    _mixed_pic_checkpoint_keys(record, fieldnames(S))
    Q = Rational{BigInt}
    record.reflection isa HybridPlasmaPIC._OpenHallIonWall &&
        record.incident_mass isa Q &&
        record.absolute_mass_rounding isa Q &&
        record.depletions isa BigInt ||
        throw(ArgumentError("mixed Hall partial wall ledger types differ from the schema"))
    return S(
        record.reflection,
        _mixed_pic_checkpoint_exchange(record.absorbed),
        record.incident_mass,
        record.absolute_mass_rounding,
        record.depletions,
    )
end

function _mixed_pic_checkpoint_wire(row::HybridPlasmaPIC._OpenHallSheathWall)
    return (
        wall = _mixed_pic_checkpoint_wire(row.wall),
        blocked_contacts = row.blocked_contacts,
        blocked_charge = row.blocked_charge,
        blocked_normal_energy = row.blocked_normal_energy,
        collected_normal_energy = row.collected_normal_energy,
        material_normal_energy = row.material_normal_energy,
        material_energy = row.material_energy,
        sheath_work = row.sheath_work,
    )
end

function _mixed_pic_sheath_wall(record)
    S = HybridPlasmaPIC._OpenHallSheathWall
    names = fieldnames(S)
    _mixed_pic_checkpoint_keys(record, names)
    values = map(name -> getproperty(record, name), Base.tail(names))
    all(i -> typeof(values[i]) === fieldtype(S, i + 1), eachindex(values)) ||
        throw(ArgumentError("mixed Hall sheath wall ledger types differ from the schema"))
    return S(_mixed_pic_partial_wall(record.wall), values...)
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
    HybridPlasmaPIC._open_hall_exchange_valid(
        S(a.count, a.mass, abs(a.charge), a.momentum, a.kinetic),
    )
    !iszero(a.mass) ||
        iszero(a.charge) ||
        throw(ArgumentError("mixed Hall checkpoint zero-mass exchange carries charge"))
    return a
end

function _mixed_pic_checkpoint_thermal(data, sim, h, source_time, count)
    work = sim.work.thermal
    names = (:energy_before, :energy_after, :ledger)
    work.conduction === nothing || (names = (names..., :conduction))
    work.thermostat === nothing || (names = (names..., :thermostat))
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
        conduction =
            _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallConductionLedger, data.conduction)
        conduction.ideal_entropy >= 0 && (
            !iszero(conduction.ideal_entropy) ||
            (iszero(conduction.represented_entropy) && iszero(conduction.energy_defect))
        ) || throw(ArgumentError("mixed Hall checkpoint conduction balance is inconsistent"))
        staged = merge(staged, (; conduction))
    end
    thermostat = if work.thermostat === nothing
        nothing
    else
        ledger_type = HybridPlasmaPIC._OpenHallThermostatLedger
        row = _mixed_pic_checkpoint_ledger(ledger_type, data.thermostat)
        history = HybridPlasmaPIC._OpenHallThermostatHistory(row, row)
        HybridPlasmaPIC._open_hall_validate_thermostat_history(work.thermostat, history, 1)
        staged = merge(staged, (thermostat = row,))
        row
    end
    bath = if bath_faces === nothing
        nothing
    else
        heat = data.boundary_heat
        directional = _mixed_pencil_directional_heat(bath_faces)
        names = (:ideal_outward, :represented_inward, :storage_defect)
        if directional
            names = (
                names...,
                :ideal_inward,
                :ideal_removed,
                :ideal_joint_entropy,
                :represented_joint_entropy,
            )
        end
        _mixed_pic_checkpoint_keys(heat, names)
        outward, represented, defect =
            heat.ideal_outward, heat.represented_inward, heat.storage_defect
        all(a -> a isa NTuple{2,Q}, (outward, represented, defect)) || throw(
            ArgumentError("mixed Hall checkpoint boundary work must be exact scalar pairs"),
        )
        z = zero(Q)
        incoming = directional ? heat.ideal_inward : map(x -> max(z, -x), outward)
        removed = directional ? heat.ideal_removed : map(x -> max(z, x), outward)
        ideal = directional ? heat.ideal_joint_entropy : z
        stored = directional ? heat.represented_joint_entropy : z
        incoming isa NTuple{2,Q} && removed isa NTuple{2,Q} && ideal isa Q && stored isa Q ||
            throw(ArgumentError("mixed Hall checkpoint boundary heat record has invalid types"))
        HybridPlasmaPIC._open_hall_finite_scalars((
            outward,
            represented,
            defect,
            incoming,
            removed,
            ideal,
            stored,
        ))
        outward == map(-, removed, incoming) && defect == map(+, outward, represented) || throw(
            ArgumentError("mixed Hall checkpoint boundary heat identities are inconsistent"),
        )
        staged = merge(staged, (boundary_heat = heat,))
        decoded =
            HybridPlasmaPIC._OpenHallBathLedger(incoming, removed, represented, ideal, stored)
        _mixed_pencil_validate_heat_ledger(decoded, bath_faces, h, sim.op, source_time; count)
    end
    HybridPlasmaPIC._open_hall_finite_scalars((before, after))
    HybridPlasmaPIC._open_hall_thermal_ledger_valid(ledger, bath, thermostat)
    after - before == ledger.delta_energy ||
        throw(ArgumentError("mixed Hall checkpoint electron energy change differs from its ledger"))
    return staged
end

function _mixed_pic_checkpoint_heat_phase(record, reservoir_phase)
    _mixed_pic_checkpoint_keys(record, (:elapsed, :cumulative))
    elapsed = record.elapsed
    elapsed isa Rational{BigInt} && elapsed >= 0 ||
        throw(ArgumentError("mixed Hall checkpoint needs nonnegative exact boundary heat time"))
    HybridPlasmaPIC._open_hall_finite_scalars(elapsed)
    cumulative =
        _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallBathLedger, record.cumulative)
    phase = (; elapsed, cumulative)
    _mixed_pencil_heat_opening(phase, reservoir_phase)
    return phase
end

function _mixed_pic_checkpoint_heat_opening(heat, h, time, step)
    exact = HybridPlasmaPIC._exact_rational
    elapsed, duration = heat.elapsed, exact(h)
    if step == 1
        elapsed == duration == exact(time) ||
            throw(ArgumentError("mixed Hall checkpoint first heat duration differs from its clock"))
    else
        spacing = exact(time) - exact(prevfloat(time))
        elapsed > duration && abs(elapsed - exact(time)) <= step * spacing ||
            throw(ArgumentError("mixed Hall checkpoint boundary heat time differs from its clock"))
    end
    return elapsed - duration
end

function _mixed_pic_checkpoint_heat_history(phase, last, opening, faces, op)
    whole = phase.cumulative
    older = HybridPlasmaPIC._OpenHallBathLedger(
        map(-, whole.inward, last.inward),
        map(-, whole.outward, last.outward),
        map(-, whole.represented_inward, last.represented_inward),
        whole.ideal_joint_entropy - last.ideal_joint_entropy,
        whole.represented_joint_entropy - last.represented_joint_entropy,
    )
    for (receipt, duration) in ((whole, phase.elapsed), (older, opening))
        _mixed_pencil_validate_heat_ledger(
            receipt,
            faces,
            duration,
            op,
            zero(duration);
            stage_split = false,
        )
    end
    _mixed_pencil_validate_bath_energies(faces, last, whole)
    return nothing
end

# Validate the accepted step-doubling level and its exact discrepancy gates.
# Return the number of equal RK4 intervals composing the last step.
function _mixed_pic_checkpoint_controller(record, controller, h, evolving)
    _mixed_pic_checkpoint_keys(
        record,
        (:level, :segments, :error, :tolerance, :pressure_error, :pressure_tolerance),
    )
    level = record.level
    level isa Int && 0 <= level <= controller.max_levels && record.segments === Int(1) << level ||
        throw(ArgumentError("mixed Hall checkpoint controller level is outside its limits"))
    HybridPlasmaPIC._open_hall_pair_duration(h, level)
    gates = (record.error, record.tolerance, record.pressure_error, record.pressure_tolerance)
    all(x -> x isa Rational{BigInt}, gates) ||
        throw(ArgumentError("mixed Hall checkpoint controller gates must be exact scalars"))
    HybridPlasmaPIC._open_hall_finite_scalars(gates)
    error, tolerance, pressure_error, pressure_tolerance = gates
    0 <= error <= tolerance &&
        0 <= pressure_error <= pressure_tolerance &&
        (evolving || (iszero(pressure_error) && iszero(pressure_tolerance))) ||
        throw(ArgumentError("mixed Hall checkpoint controller gates are inconsistent"))
    return Base.checked_mul(2, Int(1) << level)
end

function _mixed_pic_checkpoint_field(data, sim, time, step, heat_phase)
    names = (:dt, :magnetic_energy_before, :magnetic_energy_after, :field, :faces)
    thermal_work = sim.work.thermal
    thermal_work === nothing || (names = (names..., :thermal))
    sim.controller === nothing || (names = (names..., :controller))
    _mixed_pic_checkpoint_keys(data, names)
    h = data.dt
    h isa typeof(time) && isfinite(h) && 0 < h <= time ||
        throw(ArgumentError("mixed Hall checkpoint needs a positive grid-precision step duration"))
    HybridPlasmaPIC._require_resolved_dt("mixed Hall checkpoint", h)
    count =
        sim.controller === nothing ? 1 :
        _mixed_pic_checkpoint_controller(
            data.controller,
            sim.controller,
            h,
            thermal_work !== nothing,
        )
    source_time =
        heat_phase === nothing ? nothing :
        _mixed_pic_checkpoint_heat_opening(heat_phase, h, time, step)
    Q = Rational{BigInt}
    before, after = data.magnetic_energy_before, data.magnetic_energy_after
    before isa Q && after isa Q && before >= 0 && after >= 0 ||
        throw(ArgumentError("mixed Hall checkpoint needs nonnegative exact magnetic energies"))
    ledger = _mixed_pic_checkpoint_ledger(HybridPlasmaPIC._OpenHallFieldLedger, data.field)
    HybridPlasmaPIC._open_hall_field_ledger_valid(ledger)
    faces = data.faces
    _mixed_pic_checkpoint_keys(
        faces,
        (:outward_poynting, :ideal_sat_work, :sat_work, :sat_rounding_work, :assembly_work),
    )
    all(x -> x isa NTuple{2,Q}, values(faces)) || throw(
        ArgumentError("mixed Hall checkpoint magnetic face balances must be exact scalar pairs"),
    )
    HybridPlasmaPIC._open_hall_finite_scalars((before, after, values(faces)))
    after - before == ledger.delta_magnetic &&
        sum(faces.outward_poynting) == ledger.outward_poynting &&
        sum(faces.sat_work) == ledger.sat_work &&
        sum(faces.assembly_work) == ledger.assembly_work &&
        map(-, faces.sat_work, faces.ideal_sat_work) == faces.sat_rounding_work ||
        throw(ArgumentError("mixed Hall checkpoint magnetic face work differs from its ledger"))
    for side in eachindex(sim.work.sat.speeds)
        if iszero(sim.work.sat.speeds[side])
            all(
                iszero,
                (faces.ideal_sat_work[side], faces.sat_work[side], faces.assembly_work[side]),
            ) || throw(ArgumentError("mixed Hall checkpoint reports SAT work on a disabled face"))
        end
    end
    staged = merge(data, (field = ledger,))
    thermal_work === nothing && return staged
    interval =
        sim.controller === nothing ? h :
        first(HybridPlasmaPIC._open_hall_pair_duration(h, data.controller.level))
    if thermal_work.thermostat !== nothing
        exact = HybridPlasmaPIC._exact_rational
        rate = thermal_work.thermostat.configuration.rate
        maximum_rate = rate isa Real ? rate : maximum(rate)
        exact(interval) * exact(maximum_rate) < 1 ||
            throw(ArgumentError("mixed Hall checkpoint thermostat violates its interval bound"))
    end
    if _mixed_pencil_finite_bath(thermal_work.bath_faces)
        _mixed_pencil_finite_bath_violation(thermal_work.bath_faces, interval, sim.op) ===
        nothing ||
            throw(ArgumentError("mixed Hall checkpoint finite bath violates its interval bound"))
    end
    thermal = _mixed_pic_checkpoint_thermal(data.thermal, sim, h, source_time, count)
    if heat_phase !== nothing && source_time !== nothing
        last = _mixed_pencil_directional_ledger(thermal.boundary_heat)
        _mixed_pic_checkpoint_heat_history(
            heat_phase,
            last,
            source_time,
            thermal_work.bath_faces,
            sim.op,
        )
    end
    return merge(staged, (; thermal))
end

function _mixed_pic_checkpoint_phase(record, sim, species)
    config = sim.reservoir
    keys = (:time, :step, :totals, :report)
    config === nothing || (keys = (keys..., :reservoir_phase))
    heat_active = _mixed_pencil_heat_phase(sim.work.thermal)
    heat_active && (keys = (keys..., :heat_phase))
    thermostat_active = _mixed_pencil_has_thermostat(sim.work.thermal)
    thermostat_active && (keys = (keys..., :thermostat_cumulative))
    _mixed_pic_checkpoint_keys(record, keys)
    T = eltype(sim.op.L)
    HybridPlasmaPIC._validate_checkpoint_clock_state(record, T)
    time, step = record.time, record.step
    totals = _mixed_pic_checkpoint_exchange(record.totals)
    reservoir_phase = if config === nothing
        nothing
    else
        phase = record.reservoir_phase
        _mixed_pencil_reservoir_validate_phase(config, phase)
        totals.count <= config.max_particles || throw(
            ArgumentError("mixed Hall checkpoint exceeds its global reservoir population limit"),
        )
        phase
    end
    heat_phase =
        heat_active ? _mixed_pic_checkpoint_heat_phase(record.heat_phase, reservoir_phase) : nothing
    thermostat_cumulative =
        thermostat_active ?
        _mixed_pic_checkpoint_ledger(
            HybridPlasmaPIC._OpenHallThermostatLedger,
            record.thermostat_cumulative,
        ) : nothing
    if iszero(step)
        isequal(time, zero(T)) && record.report === nothing || throw(
            ArgumentError("mixed Hall checkpoint step zero must have zero time and no report"),
        )
        reservoir_phase === nothing ||
            iszero(reservoir_phase.elapsed) ||
            throw(
                ArgumentError(
                    "mixed Hall checkpoint step-zero reservoir phase must have zero elapsed duration",
                ),
            )
        if heat_phase !== nothing
            iszero(heat_phase.elapsed) &&
                _mixed_pic_checkpoint_wire(heat_phase.cumulative) ==
                _mixed_pic_checkpoint_wire(HybridPlasmaPIC._OpenHallBathLedger()) ||
                throw(ArgumentError("step-zero mixed Hall heat phase must be empty"))
            faces = sim.work.thermal.bath_faces
            energies = HybridPlasmaPIC._open_hall_finite_bath_energies(faces, heat_phase.cumulative)
            _mixed_pencil_admit_bath_energy(faces, energies)
        end
        _mixed_pencil_validate_thermostat_history(
            sim.work.thermal,
            nothing,
            thermostat_cumulative,
            step,
        )
        return (;
            time,
            step,
            totals,
            reservoir_phase,
            report = nothing,
            heat_phase,
            thermostat_cumulative,
        )
    end
    data = record.report
    report_keys = (
        :field,
        :exits,
        :ion_before,
        :ion_after,
        :ion_energy_change,
        :ion_energy_lost,
        :kick_energy,
        :kick_work,
        :kick_momentum,
        :kick_defect,
    )
    config === nothing ||
        (report_keys = (report_keys..., :born, :ion_energy_injected, :reservoir_draws))
    walls = sim.ion_boundary
    walls === nothing || (report_keys = (report_keys..., :ion_wall))
    _mixed_pic_checkpoint_keys(data, report_keys)
    field = _mixed_pic_checkpoint_field(data.field, sim, time, step, heat_phase)
    _mixed_pencil_validate_thermostat_history(sim.work.thermal, field, thermostat_cumulative, step)
    data.exits isa Vector && length(data.exits) == Base.checked_mul(2, length(species)) ||
        throw(ArgumentError("mixed Hall checkpoint needs one exit total per species and face"))
    exits =
        HybridPlasmaPIC._OpenHallExchange[_mixed_pic_checkpoint_exchange(row) for row in data.exits]
    exact = HybridPlasmaPIC._exact_rational
    for (i, (q, m)) in enumerate(species), side = 1:2
        event = exits[2*(i-1)+side]
        event.charge * exact(m) == event.mass * exact(q) || throw(
            ArgumentError("mixed Hall checkpoint exit charge and mass differ from species factors"),
        )
    end
    before = _mixed_pic_checkpoint_exchange(data.ion_before)
    after = _mixed_pic_checkpoint_exchange(data.ion_after)
    Q = Rational{BigInt}
    energy = (
        data.ion_energy_change,
        data.ion_energy_lost,
        data.kick_energy,
        data.kick_work,
        data.kick_defect,
    )
    all(x -> x isa Q, energy) && data.kick_momentum isa NTuple{3,Q} ||
        throw(ArgumentError("mixed Hall checkpoint ion work must use exact scalar records"))
    HybridPlasmaPIC._open_hall_finite_scalars((energy, data.kick_momentum))
    add = HybridPlasmaPIC._open_hall_exchange_add
    empty = HybridPlasmaPIC._OpenHallExchange()
    lost = foldl(add, exits; init = empty)
    births =
        config === nothing ? nothing :
        _mixed_pic_checkpoint_births(data, config, reservoir_phase, field.dt, time, step, species)
    added = births === nothing ? empty : foldl(add, births; init = empty)
    supply = add(before, added)
    wall = get(data, :ion_wall, nothing)
    if walls isa HybridPlasmaPIC._OpenHallPartialIonBoundary
        wall isa Vector && length(wall) == length(exits) ||
            throw(ArgumentError("mixed Hall needs one partial wall row per species and face"))
        wall = HybridPlasmaPIC._OpenHallPartialIonWall[_mixed_pic_partial_wall(row) for row in wall]
    elseif walls isa HybridPlasmaPIC._OpenHallSheathIonBoundary
        wall isa Vector && length(wall) == length(exits) ||
            throw(ArgumentError("mixed Hall needs one sheath wall row per species and face"))
        wall = HybridPlasmaPIC._OpenHallSheathWall[_mixed_pic_sheath_wall(row) for row in wall]
    end
    _mixed_pencil_validate_ion_wall(walls, wall, exits, sim.op.L[1], supply.count, species)
    loss = _mixed_pencil_wall_loss(lost, wall)
    accounted = add(after, loss)
    HybridPlasmaPIC._open_hall_exchange_equal(after, totals) &&
        accounted.count == supply.count &&
        accounted.mass == supply.mass &&
        accounted.charge == supply.charge &&
        accounted.kinetic == supply.kinetic + data.kick_energy &&
        accounted.momentum ==
        _mixed_pencil_ion_momentum(supply.momentum, data.kick_momentum, wall) &&
        after.kinetic - before.kinetic == data.ion_energy_change &&
        loss.kinetic == data.ion_energy_lost &&
        data.kick_energy - data.kick_work == data.kick_defect ||
        throw(ArgumentError("mixed Hall checkpoint ion inventory and work do not close"))
    report = merge(data, (field = field, exits = exits, ion_before = before, ion_after = after))
    walls === nothing || (report = merge(report, (ion_wall = wall,)))
    if births !== nothing
        supply.count <= config.max_particles ||
            throw(ArgumentError("saved pre-exit ion count exceeds its limit"))
        data.ion_energy_injected isa Q && data.ion_energy_injected == added.kinetic ||
            throw(ArgumentError("mixed Hall checkpoint birth energy differs from its receipt"))
        report = merge(report, (born = births,))
    end
    return (; time, step, totals, reservoir_phase, report, heat_phase, thermostat_cumulative)
end

function _mixed_pic_checkpoint_births(data, config, phase, h, time, step, species)
    exact = HybridPlasmaPIC._exact_rational
    elapsed, duration = phase.elapsed, exact(h)
    elapsed >= duration ||
        throw(ArgumentError("mixed Hall checkpoint reservoir elapsed time precedes its last step"))
    if step == 1
        elapsed == duration == exact(time) ||
            throw(ArgumentError("mixed Hall checkpoint first-step duration differs from its clock"))
    else
        # Each nearest-rounded positive clock addition loses at most this
        # final finite clock spacing, including an upper binade transition.
        spacing = exact(time) - exact(prevfloat(time))
        abs(elapsed - exact(time)) <= step * spacing || throw(
            ArgumentError(
                "mixed Hall checkpoint reservoir duration differs from its represented clock",
            ),
        )
    end
    data.born isa Vector && length(data.born) == length(config.rates) ||
        throw(ArgumentError("mixed Hall checkpoint needs one birth receipt per species and face"))
    births =
        HybridPlasmaPIC._OpenHallExchange[_mixed_pic_checkpoint_exchange(row) for row in data.born]
    total = BigInt(0)
    for (s, (q, m)) in enumerate(species), face = 1:2
        slot = 2 * (s - 1) + face
        closing_count = _mixed_pencil_reservoir_cumulative(config, slot, elapsed)
        opening_count = _mixed_pencil_reservoir_cumulative(config, slot, elapsed - duration)
        n, _ = HybridPlasmaPIC._open_hall_split_carry(closing_count)
        previous, _ = HybridPlasmaPIC._open_hall_split_carry(opening_count)
        count = n - previous
        weight = exact(config.sources[s][face].weight) * count
        receipt = births[slot]
        receipt.count == count &&
            receipt.mass == exact(m) * weight &&
            receipt.charge == exact(q) * weight || throw(
            ArgumentError("mixed Hall checkpoint birth receipt differs from its elapsed face flux"),
        )
        total += count
    end
    data.reservoir_draws isa BigInt &&
        0 <= data.reservoir_draws <= config.max_draws &&
        total <= config.max_births &&
        (iszero(data.reservoir_draws) == iszero(total)) ||
        throw(ArgumentError("mixed Hall checkpoint birth or draw count differs from its limits"))
    return births
end

function _mixed_pic_checkpoint_agreement(sim, dir, repartition)
    return _agree_configuration(sim.op.comm, _MIXED_PIC_CHECKPOINT) do
        dir isa AbstractString && !isempty(dir) ||
            throw(ArgumentError("mixed Hall checkpoint directory must be a nonempty string"))
        repartition isa Bool ||
            throw(ArgumentError("mixed Hall checkpoint repartition must be Bool"))
        String(dir), _mixed_pic_checkpoint_config(sim), repartition
    end
end

function _mixed_pic_manifest(path, configuration; repartition = false)
    !islink(path) && isfile(path) ||
        throw(ArgumentError("mixed Hall checkpoint manifest must be an ordinary file"))
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _mixed_pic_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 &&
        envelope.model === :pencil_mixed_hall_pic_manifest &&
        envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("unsupported mixed Hall checkpoint manifest envelope"))
    sha = _pencil_checkpoint_digest(envelope.sha256, _MIXED_PIC_CHECKPOINT)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == sha ||
        throw(ArgumentError("mixed Hall checkpoint manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    _mixed_pic_checkpoint_keys(
        record,
        (:configuration, :phase, :generation, :rank_files, :rank_sha256),
    )
    expected = if repartition
        _mixed_pic_checkpoint_keys(record.configuration, keys(configuration))
        geometry = record.configuration.geometry
        _mixed_pic_checkpoint_keys(geometry, keys(configuration.geometry))
        owned = geometry.owned
        owned isa Tuple && !isempty(owned) ||
            throw(ArgumentError("mixed Hall checkpoint needs a nonempty saved pencil cover"))
        ranges = _pencil_checkpoint_source_ranges(
            owned,
            configuration.geometry.n,
            length(owned),
            _MIXED_PIC_CHECKPOINT_LABEL,
        )
        merge(configuration, (geometry = merge(configuration.geometry, (owned = ranges,)),))
    else
        configuration
    end
    typeof(record.configuration) === typeof(expected) && isequal(record.configuration, expected) ||
        throw(ArgumentError("mixed Hall checkpoint configuration differs from the destination"))
    record.generation isa String ||
        throw(ArgumentError("mixed Hall checkpoint generation must be a string"))
    _pencil_checkpoint_generation_name(
        record.generation,
        _MIXED_PIC_GENERATION,
        _MIXED_PIC_CHECKPOINT_LABEL,
    )
    files = ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, length(expected.geometry.owned))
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
        schema = 1,
        model = :pencil_mixed_hall_pic_manifest,
        payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

function _mixed_pic_checkpoint_local_fields(B, pe, sim, owned = sim.layout.by_rank[sim.layout.rank])
    op = sim.op
    T, D = eltype(op.L), length(op.n)
    B isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("mixed Hall checkpoint needs three ordinary magnetic arrays"))
    if sim.work.thermal === nothing
        pe === nothing ||
            throw(ArgumentError("isothermal mixed Hall checkpoint must derive pressure"))
    else
        pe isa Array{T,D} && all(>(zero(T)), pe) || throw(
            ArgumentError("mixed Hall checkpoint needs strictly positive stored electron pressure"),
        )
    end
    arrays = pe === nothing ? B : (B..., pe)
    shape = map(length, owned)
    for a in arrays
        size(a) == shape ||
            throw(DimensionMismatch("mixed Hall checkpoint array does not match the local pencil"))
        HybridPlasmaPIC._mixed_finite(a, "mixed Hall checkpoint field")
    end
    for x in (1, op.n[1])
        all(HybridPlasmaPIC._particle_stored_zero, selectdim(B[1], 1, x)) || throw(
            ArgumentError("mixed Hall checkpoint magnetic field has nonzero normal face values"),
        )
    end
    return arrays
end

function _mixed_pic_checkpoint_rank(state, manifest, sim, rank)
    _mixed_pic_checkpoint_keys(
        state,
        (:schema, :generation, :rank, :owned, :time, :step, :B, :pressure, :species),
    )
    owned = manifest.configuration.geometry.owned[rank]
    phase = manifest.phase
    state.schema === manifest.configuration.schema &&
        isequal(state.generation, manifest.generation) &&
        state.rank === rank &&
        isequal(state.owned, owned) &&
        isequal(state.time, phase.time) &&
        state.step === phase.step || throw(
        ArgumentError("mixed Hall checkpoint rank, layout or phase differs from the manifest"),
    )
    arrays = _mixed_pic_checkpoint_local_fields(state.B, state.pressure, sim, owned)
    scalars = manifest.configuration.species
    state.species isa Vector && length(state.species) == length(scalars) || throw(
        ArgumentError("mixed Hall checkpoint population order differs from the configuration"),
    )
    T, D = eltype(sim.op.L), length(sim.op.n)
    P = HybridPlasmaPIC._ElectrostaticHostParticle{D,T}
    particles = P[]
    for (row, qm) in zip(state.species, scalars)
        _mixed_pic_checkpoint_keys(row, (:x, :v, :weight, :id, :tag, :q, :m))
        ps = HybridPlasmaPIC._checkpoint_species(row, Val(D), T)
        ps isa P && isequal((ps.q, ps.m), qm) || throw(
            ArgumentError("mixed Hall checkpoint requires ordinary populations with exact q/m"),
        )
        _pencil_pic_population(ps)
        push!(particles, ps)
    end
    _pencil_owned_particles(particles, sim.op, owned)
    particle_arrays =
        Tuple(a for ps in particles for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    HybridPlasmaPIC._mixed_noalias((arrays..., particle_arrays...), _MIXED_PIC_CHECKPOINT)
    return particles
end

function _mixed_pic_checkpoint_verify(phase, B, pe, species, sim)
    op, report = sim.op, phase.report
    totals = _mixed_pencil_pic_totals(species, op)
    if sim.reservoir !== nothing
        inventory = _mixed_pencil_reservoir_ids(sim.reservoir, species, op)
        cursor = phase.reservoir_phase
        inventory.count == totals.count &&
            all(s -> inventory.high[s] < cursor.next_index[s], eachindex(inventory.high)) || throw(
            ArgumentError("mixed Hall checkpoint population IDs exceed the saved reservoir phase"),
        )
        if iszero(phase.step)
            map(i -> i + UInt64(1), inventory.high) == cursor.initial_next_index || throw(
                ArgumentError(
                    "mixed Hall checkpoint initial reservoir indices disagree with the seed IDs",
                ),
            )
        end
    end
    if report === nothing
        HybridPlasmaPIC._mpi_collective_stage(
            op.comm,
            _MIXED_PIC_CHECKPOINT,
            "initial particle inventory",
        ) do
            HybridPlasmaPIC._open_hall_exchange_equal(phase.totals, totals) || throw(
                ArgumentError(
                    "mixed Hall checkpoint particle inventory differs from its exact total",
                ),
            )
        end
        return nothing
    end
    z = zero(Rational{BigInt})
    energy = _pencil_exact_sum(
        op.comm,
        _MIXED_PIC_CHECKPOINT,
        "owned checkpoint energies",
        "global checkpoint energies",
        (z, z),
        (a, b) -> map(+, a, b),
    ) do
        magnetic =
            prod(HybridPlasmaPIC._exact_rational, op.dx) * HybridPlasmaPIC._mixed_qdot(B, B, op) / 2
        thermal =
            pe === nothing ? z :
            HybridPlasmaPIC._open_hall_electron_internal(op, sim.physics.closure.γ, pe)
        return magnetic, thermal
    end
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PIC_CHECKPOINT,
        "final checkpoint balances",
    ) do
        HybridPlasmaPIC._open_hall_exchange_equal(phase.totals, totals) || throw(
            ArgumentError("mixed Hall checkpoint particle inventory differs from its exact total"),
        )
        energy[1] == report.field.magnetic_energy_after || throw(
            ArgumentError("mixed Hall checkpoint magnetic energy differs from its last report"),
        )
        pe === nothing ||
            energy[2] == report.field.thermal.energy_after ||
            throw(
                ArgumentError("mixed Hall checkpoint electron energy differs from its last report"),
            )
    end
    return nothing
end

function _mixed_pic_checkpoint_validate_B(B, sim, controls)
    op, work = sim.op, sim.work.projection
    source = MPI.Allreduce(_mixed_pencil_vector_max(B), MPI.MAX, op.comm)
    state = _mixed_pencil_direct_constraints(
        B,
        op,
        work,
        controls.state_rtol,
        controls.state_atol,
        source,
    )
    state.passed || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed checkpoint B state constraint gate",
            state,
        ),
    )
    return nothing
end

_mixed_pic_checkpoint_generation(dir, generation) = _pencil_checkpoint_generation_path(
    dir,
    generation,
    _MIXED_PIC_GENERATION,
    _MIXED_PIC_CHECKPOINT_LABEL,
)

_mixed_pic_checkpoint_cleanup(dir, generation, nranks) = _pencil_checkpoint_remove_generation(
    dir,
    generation,
    nranks,
    _MIXED_PIC_GENERATION,
    _MIXED_PIC_CHECKPOINT_LABEL,
)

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
    raw_dir, configuration, _ = _mixed_pic_checkpoint_agreement(sim, dir, false)
    phase = first(
        _agree_configuration(comm, context) do
            wire = (
                time = state.time,
                step = state.step,
                totals = _mixed_pic_checkpoint_wire(state.totals),
                report = _mixed_pic_checkpoint_wire(state.report),
            )
            sim.reservoir === nothing ||
                (wire = merge(wire, (; reservoir_phase = state.reservoir_phase)))
            state.heat_phase === nothing || (
                wire = merge(wire, (; heat_phase = _mixed_pic_checkpoint_wire(state.heat_phase)))
            )
            if state.thermostat_cumulative !== nothing
                thermostat_cumulative = _mixed_pic_checkpoint_wire(state.thermostat_cumulative)
                wire = merge(wire, (; thermostat_cumulative))
            end
            (wire,)
        end,
    )
    snapshot, decoded_phase =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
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
                schema = configuration.schema,
                rank = rank,
                owned = sim.layout.by_rank[rank],
                time = state.time,
                step = state.step,
                B = B,
                pressure = pe,
                species = deepcopy(map(HybridPlasmaPIC._checkpoint_particle_state, state.species)),
            )
            return snapshot, _mixed_pic_checkpoint_phase(phase, sim, configuration.species)
        end
    _mixed_pic_checkpoint_validate_B(state.fields.B, sim, configuration.physics.controls)
    _mixed_pic_checkpoint_verify(decoded_phase, snapshot.B, snapshot.pressure, state.species, sim)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "root directory setup") do
        rank == 1 && mkpath(raw_dir)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest_path = joinpath(directory, _MIXED_PIC_MANIFEST)
    previous, owned_generation =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
            rank == 1 || return (nothing, "")
            previous = if ispath(manifest_path) || islink(manifest_path)
                saved = _mixed_pic_manifest(manifest_path, configuration)
                _mixed_pic_checkpoint_phase(saved.phase, sim, configuration.species)
                location = _mixed_pic_checkpoint_generation(directory, saved.generation)
                for (file, digest) in zip(saved.rank_files, saved.rank_sha256)
                    _pencil_checkpoint_file_digest(joinpath(location, file), context) == digest || throw(
                        ArgumentError("superseded mixed Hall checkpoint rank checksum mismatch"),
                    )
                end
                saved
            else
                nothing
            end
            return previous,
            basename(mktempdir(directory; prefix = _MIXED_PIC_GENERATION, cleanup = false))
        end
    published = false
    try
        generation = _pencil_checkpoint_broadcast_generation(
            owned_generation,
            comm,
            rank - 1,
            _MIXED_PIC_GENERATION,
            _MIXED_PIC_CHECKPOINT_LABEL,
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
            digests = map(
                file -> _pencil_checkpoint_file_digest(joinpath(location, file), context),
                files,
            )
            manifest = (
                configuration = configuration,
                phase = phase,
                generation = generation,
                rank_files = files,
                rank_sha256 = digests,
            )
            !islink(manifest_path) ||
                throw(ArgumentError("mixed Hall checkpoint manifest must be an ordinary file"))
            HybridPlasmaPIC._atomic_serialize(manifest_path, _mixed_pic_manifest_envelope(manifest))
            published = true
            return nothing
        end
    catch original
        _mixed_pic_checkpoint_terminal(original) && rethrow()
        failure = CapturedException(original, catch_backtrace())
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 1 &&
                    !published &&
                    _mixed_pic_checkpoint_cleanup(directory, owned_generation, nranks)
            end
        catch cleanup_error
            _mixed_pic_checkpoint_terminal(cleanup_error) && rethrow()
            throw(
                CompositeException([failure, CapturedException(cleanup_error, catch_backtrace())]),
            )
        end
        rethrow()
    end
    try
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded generation cleanup") do
            rank == 1 &&
                previous !== nothing &&
                _mixed_pic_checkpoint_cleanup(directory, previous.generation, nranks)
        end
    catch cleanup_error
        _mixed_pic_checkpoint_terminal(cleanup_error) && rethrow()
        throw(
            CompositeException([
                ErrorException(
                    "mixed Hall checkpoint was published, but superseded-file cleanup failed",
                ),
                CapturedException(cleanup_error, catch_backtrace()),
            ]),
        )
    end
    return manifest_path
end

function _mixed_pic_checkpoint_restore_matching(sim, manifest, location)
    op, context = sim.op, _MIXED_PIC_CHECKPOINT
    saved, particles, phase =
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "rank restore validation") do
            rank = sim.layout.rank
            file = joinpath(location, manifest.rank_files[rank])
            phase = _mixed_pic_checkpoint_phase(manifest.phase, sim, manifest.configuration.species)
            saved = _pencil_checkpoint_rank_state(file, manifest.rank_sha256[rank], context)
            return saved, _mixed_pic_checkpoint_rank(saved, manifest, sim, rank), phase
        end
    _mixed_pic_checkpoint_verify(phase, saved.B, saved.pressure, particles, sim)
    return HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "detached field preparation") do
        function owned(a)
            field = HybridPlasmaPIC.distributed_field(op)
            copyto!(parent(field), a)
            return field
        end
        B = map(owned, saved.B)
        pe = saved.pressure === nothing ? nothing : owned(saved.pressure)
        return B, pe, particles, phase
    end
end

function _mixed_pic_checkpoint_overlap(
    a::NTuple{D,UnitRange{Int}},
    b::NTuple{D,UnitRange{Int}},
) where {D}
    return ntuple(d -> max(first(a[d]), first(b[d])):min(last(a[d]), last(b[d])), Val(D))
end

function _mixed_pic_checkpoint_remap_packets(sim, manifest, location, source)
    layout = sim.layout
    nranks = length(layout.by_rank)
    outgoing = [UInt8[] for _ = 1:nranks]
    iszero(source) && return outgoing
    file = joinpath(location, manifest.rank_files[source])
    saved = _pencil_checkpoint_rank_state(file, manifest.rank_sha256[source], _MIXED_PIC_CHECKPOINT)
    particles = _mixed_pic_checkpoint_rank(saved, manifest, sim, source)
    P = eltype(particles)
    migrants = [Tuple{Int,P}[] for _ = 1:nranks]
    for (s, ps) in enumerate(particles)
        indices = [Int[] for _ = 1:nranks]
        for p in eachindex(ps.weight)
            anchor = _pencil_particle_anchor(ps, sim.op, p)
            push!(indices[_pencil_node_owner(layout, anchor)], p)
        end
        for r in eachindex(indices)
            isempty(indices[r]) ||
                push!(migrants[r], (s, HybridPlasmaPIC._subset_particles(ps, indices[r])))
        end
    end
    old = manifest.configuration.geometry.owned[source]
    for r in eachindex(layout.by_rank)
        overlap = _mixed_pic_checkpoint_overlap(old, layout.by_rank[r])
        if any(isempty, overlap)
            isempty(migrants[r]) || throw(
                ArgumentError("mixed Hall checkpoint migrant lies outside its source intersection"),
            )
            continue
        end
        indices = map(
            (box, region) -> (first(region)-first(box)+1):(last(region)-first(box)+1),
            old,
            overlap,
        )
        B = map(a -> a[indices...], saved.B)
        pe = saved.pressure === nothing ? nothing : saved.pressure[indices...]
        outgoing[r] = HybridPlasmaPIC._serialize_mpi_payload((
            source = source,
            B = B,
            pressure = pe,
            species = migrants[r],
        ))
    end
    return outgoing
end

function _mixed_pic_checkpoint_accept_packet!(
    targets,
    particles::Vector{P},
    payload,
    source,
    overlap,
    sim,
) where {P}
    packet = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, payload)
    _mixed_pic_checkpoint_keys(packet, (:source, :B, :pressure, :species))
    packet.source === source ||
        throw(ArgumentError("mixed Hall checkpoint remap packet came from the wrong source"))
    arrays = _mixed_pic_checkpoint_local_fields(packet.B, packet.pressure, sim, overlap)
    order = ntuple(identity, length(overlap))
    _pencil_checkpoint_copy_intersection!(targets, arrays, overlap, overlap, order)
    packet.species isa Vector{Tuple{Int,P}} ||
        throw(ArgumentError("mixed Hall checkpoint remap packet has invalid particle storage"))
    previous = 0
    for (s, ps) in packet.species
        previous < s <= length(particles) ||
            throw(ArgumentError("mixed Hall checkpoint remap populations are out of order"))
        dst = particles[s]
        isequal((ps.q, ps.m), (dst.q, dst.m)) ||
            throw(ArgumentError("mixed Hall checkpoint remap population factors differ"))
        _pencil_pic_population(ps)
        _pencil_owned_particles((ps,), sim.op, overlap)
        HybridPlasmaPIC.append_particles!(dst, ps)
        previous = s
    end
    return length(CartesianIndices(overlap))
end

function _mixed_pic_checkpoint_restore_repartitioned(sim, manifest, location)
    op, context = sim.op, _MIXED_PIC_CHECKPOINT
    rank = sim.layout.rank
    owner = sim.layout.by_rank[rank]
    nranks = length(sim.layout.by_rank)
    sources = manifest.configuration.geometry.owned
    B, pe, targets, particles, phase =
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "repartitioned state allocation") do
            phase = _mixed_pic_checkpoint_phase(manifest.phase, sim, manifest.configuration.species)
            T, D = eltype(op.L), length(op.n)
            P = HybridPlasmaPIC._ElectrostaticHostParticle{D,T}
            magnetic = ntuple(_ -> HybridPlasmaPIC.distributed_field(op), 3)
            pressure =
                sim.work.thermal === nothing ? nothing : HybridPlasmaPIC.distributed_field(op)
            fields = pressure === nothing ? magnetic : (magnetic..., pressure)
            particles = P[
                HybridPlasmaPIC.ParticleSet{D,T}(0; q, m) for
                (q, m) in manifest.configuration.species
            ]
            return magnetic, pressure, map(PencilArrays.global_view, fields), particles, phase
        end
    copied = 0
    for start = 1:nranks:length(sources)
        readers = min(nranks, length(sources) - start + 1)
        source = rank <= readers ? start + (rank - 1) : 0
        packets =
            HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "repartitioned source read") do
                _mixed_pic_checkpoint_remap_packets(sim, manifest, location, source)
            end
        incoming = HybridPlasmaPIC._mpi_alltoallv_bytes(packets, op.comm)
        copied = HybridPlasmaPIC._mpi_collective_stage(
            op.comm,
            context,
            "repartitioned intersection assembly",
        ) do
            # Increasing reader index gives increasing source-shard order.
            count = copied
            for (reader, bytes) in enumerate(incoming)
                if reader > readers
                    isempty(bytes) || throw(
                        ArgumentError("mixed Hall checkpoint remap has an unexpected sender"),
                    )
                    continue
                end
                saved_rank = start + (reader - 1)
                overlap = _mixed_pic_checkpoint_overlap(owner, sources[saved_rank])
                if any(isempty, overlap)
                    isempty(bytes) || throw(
                        ArgumentError("mixed Hall checkpoint remap has an unexpected intersection"),
                    )
                    continue
                end
                isempty(bytes) &&
                    throw(ArgumentError("mixed Hall checkpoint remap omitted an intersection"))
                cells = _mixed_pic_checkpoint_accept_packet!(
                    targets,
                    particles,
                    bytes,
                    saved_rank,
                    overlap,
                    sim,
                )
                count = Base.checked_add(count, cells)
            end
            return count
        end
    end
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        context,
        "repartitioned cover and particle ownership",
    ) do
        copied == length(parent(B[1])) || throw(
            ArgumentError(
                "mixed Hall checkpoint intersections do not cover the destination pencil",
            ),
        )
        _pencil_owned_particles(particles, op, sim.layout)
    end
    _mixed_pic_checkpoint_verify(
        phase,
        map(parent, B),
        pe === nothing ? nothing : parent(pe),
        particles,
        sim,
    )
    return B, pe, particles, phase
end

"""
    load_mpi_checkpoint!(sim::_DistributedMixedHallPIC, dir; repartition=false) -> sim

Restore into an existing simulation with matching particle shape, physics and controls.
By default the physical pencils must also match. With `repartition=true`,
redistribute field intersections and particle records to a different rank
count or physical layout. The stored fields, exact phase and report retain
their values. Owned moments, the Ohm field, current and isothermal pressure
are rebuilt before a complete replacement state publishes on every rank.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(
    sim::_DistributedMixedHallPIC,
    dir;
    repartition = false,
)
    op = sim.op
    comm, context = op.comm, _MIXED_PIC_CHECKPOINT
    raw_dir, configuration, repartition = _mixed_pic_checkpoint_agreement(sim, dir, repartition)
    manifest, location = _agree_configuration(comm, context) do
        directory = realpath(raw_dir)
        record = _mixed_pic_manifest(
            joinpath(directory, _MIXED_PIC_MANIFEST),
            configuration;
            repartition,
        )
        record, _mixed_pic_checkpoint_generation(directory, record.generation)
    end
    B, pe, particles, phase =
        if isequal(manifest.configuration.geometry.owned, configuration.geometry.owned)
            _mixed_pic_checkpoint_restore_matching(sim, manifest, location)
        else
            _mixed_pic_checkpoint_restore_repartitioned(sim, manifest, location)
        end
    _mixed_pic_checkpoint_validate_B(B, sim, configuration.physics.controls)
    moments = _mixed_pencil_pic_moments(
        op,
        particles,
        sim.layout,
        configuration.physics.floor;
        shape = sim.shape,
    )
    fields = _mixed_pencil_pic_fields(B, moments, sim.physics, op, sim.work, pe)
    prepared =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "restore publication preflight") do
            candidate = _MixedPencilPICState(
                phase.time,
                phase.step,
                fields,
                particles,
                phase.totals,
                phase.reservoir_phase,
                phase.report,
                phase.heat_phase,
                phase.thermostat_cumulative,
            )
            candidate isa typeof(sim.state[]) || throw(
                ArgumentError(
                    "mixed Hall checkpoint prepared state storage differs from the destination",
                ),
            )
            return candidate
        end
    sim.state[] = prepared
    return sim
end
