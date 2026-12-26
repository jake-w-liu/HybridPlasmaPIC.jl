const _MIXED_PENCIL_ADVANCE = "Distributed mixed Hall advance"

mutable struct DistributedMixedHallStepWorkspace{S,P,R,H}
    const sat::S
    const projection::P
    const predicted::NTuple{3,R}
    const stage::NTuple{3,R}
    const rates::NTuple{4,NTuple{3,R}}
    const thermal::H
end

"""
    distributed_mixed_hall_step_workspace(op; targets, sat_speeds,
                                          electron_inflow_pressure=nothing,
                                          electron_outward_heat_flux=nothing,
                                          electron_thermal_bath=nothing,
                                          electron_conductivity=nothing,
                                          electron_temperature_relaxation=nothing,
                                          specular_faces=(false, false))

Collectively allocate private scratch for a projected RK4 magnetic advance with
fixed tangential SAT controls. The default speeds and targets are zero. Each
rank retains only its owned fields and multiplier rows. The workspace and its
operator belong to one caller at a time. Supply a positive pressure pair
(low x, high x) to allocate coupled evolving electron pressure scratch.
An optional signed heat flux pair uses the same face order. Positive flux
removes electron energy and negative flux supplies it. Supply a nonnegative
conductivity scalar or one coefficient per spatial axis to diffuse electron
temperature on the owned edge graph. A named tuple with `parallel`,
`perpendicular`, `reference_temperature` and `magnetic_scale` selects
capped Spitzer field-aligned conduction on the RK-stage magnetic field.
Include `electron_mass` and `alpha` together for free-streaming saturation.
Each `electron_thermal_bath` face
accepts `nothing`, `(coefficient, temperature)` or `(outward_flux,)` as a
named tuple with the documented keys. The outward flux can be affine,
`(outward_flux=(intercept=..., slope=...),)`. Configure at most one law per face.
A finite Robin bath also takes a positive `heat_capacity` for the full face.
Supply `electron_temperature_relaxation=(rate=ν, temperature=Θref)` for the
volumetric source. Scalars or globally sized grid-precision arrays must
agree across ranks. The stage reads the profile on its owned logical ranges.
`specular_faces` marks the x faces that reflect every ion. Electrons then carry
their enthalpy through the face only with the current.
"""
function HybridPlasmaPIC.distributed_mixed_hall_step_workspace(
    op::DistributedMixedShockOperators{D,T};
    targets = ((zero(T), zero(T)), (zero(T), zero(T))),
    sat_speeds = (zero(T), zero(T)),
    electron_inflow_pressure = nothing,
    electron_outward_heat_flux = nothing,
    electron_thermal_bath = nothing,
    electron_conductivity = nothing,
    electron_temperature_relaxation = nothing,
    specular_faces = (false, false),
) where {D,T}
    inflow, bath, conductivity, thermostat = _agree_configuration(op.comm, _MIXED_PENCIL_ADVANCE) do
        specular_faces isa NTuple{2,Bool} ||
            throw(ArgumentError("mixed Hall specular_faces must be a (low, high) Bool pair"))
        faces = _mixed_pencil_inflow_pressure(electron_inflow_pressure, T)
        bath = _mixed_pencil_bath_faces(electron_outward_heat_flux, electron_thermal_bath, T)
        faces !== nothing ||
            bath === nothing ||
            throw(ArgumentError("mixed Hall boundary heat requires electron inflow pressures"))
        conductivity = _mixed_pencil_conductivity(op, electron_conductivity)
        faces !== nothing ||
            conductivity === nothing ||
            throw(
                ArgumentError("mixed Hall electron conduction requires electron inflow pressures"),
            )
        thermostat = HybridPlasmaPIC._open_hall_thermostat_parameters(
            T,
            op.n,
            electron_temperature_relaxation,
        )
        faces !== nothing ||
            thermostat === nothing ||
            throw(ArgumentError("mixed Hall thermostat requires electron inflow pressures"))
        faces, bath, conductivity, thermostat, specular_faces
    end
    sat = HybridPlasmaPIC.distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)
    projection = HybridPlasmaPIC.distributed_mixed_hall_projection_workspace(op)
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "workspace allocation",
    ) do
        V() = ntuple(_ -> HybridPlasmaPIC.distributed_field(op), 3)
        DistributedMixedHallStepWorkspace(
            sat,
            projection,
            V(),
            V(),
            ntuple(_ -> V(), 4),
            _mixed_pencil_thermal_workspace(
                op,
                inflow,
                specular_faces,
                bath,
                conductivity,
                thermostat,
            ),
        )
    end
end

function _mixed_pencil_admit_bath_energy(faces, energy)
    finite = _mixed_pencil_finite_bath(faces)
    if !finite
        energy === nothing ||
            throw(ArgumentError("mixed Hall bath energy requires a finite Robin face"))
        return nothing
    end
    energy isa Tuple{Any,Any} ||
        throw(ArgumentError("mixed Hall finite baths need a (low, high) opening energy pair"))
    return ntuple(Val(2)) do side
        value = energy[side]
        if !HybridPlasmaPIC._open_hall_finite_bath(faces[side])
            value === nothing || throw(
                ArgumentError("mixed Hall nonfinite-capacity faces need a nothing energy slot"),
            )
            return nothing
        end
        value isa Union{Integer,Rational,Float16,Float32,Float64,BigFloat} &&
            isfinite(value) &&
            value > 0 || throw(
            ArgumentError("mixed Hall finite bath opening energy must be positive and finite"),
        )
        HybridPlasmaPIC._exact_rational(value)
    end
end

function _mixed_pencil_advance_preflight(
    out,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    dt,
    settings,
    pressure,
    source_time,
    bath_energy,
) where {D,T}
    configuration = _agree_configuration(op.comm, _MIXED_PENCIL_ADVANCE) do
        work isa DistributedMixedHallStepWorkspace && work.sat.hall.op === op || throw(
            ArgumentError("distributed mixed Hall step workspace must belong to this operator"),
        )
        physics isa HybridPlasmaPIC.HybridModel ||
            throw(ArgumentError("distributed mixed Hall advance requires a HybridModel"))
        closure = physics.closure
        thermal = work.thermal
        conduction = nothing
        if pressure === nothing
            closure isa HybridPlasmaPIC.IsothermalElectrons{T} && thermal === nothing || throw(
                ArgumentError(
                    "distributed mixed Hall magnetic advance requires grid-precision isothermal electrons and isothermal scratch",
                ),
            )
            electron = (
                temperature = HybridPlasmaPIC._require_finite_nonnegative_real("Te", closure.Te, T),
            )
            pressure_inputs = pressure_outputs = ()
        else
            closure isa HybridPlasmaPIC.EvolvingElectrons{T} &&
                thermal isa _MixedPencilThermalWork{D,T} || throw(
                ArgumentError(
                    "distributed mixed Hall pressure advance requires grid-precision EvolvingElectrons and inflow pressures",
                ),
            )
            bath = HybridPlasmaPIC._open_hall_bath_faces(
                thermal.bath_faces,
                T;
                allow_affine = true,
                allow_finite = true,
            )
            isequal(bath, thermal.bath_faces) || throw(
                ArgumentError(
                    "distributed mixed Hall workspace contains noncanonical boundary heat laws",
                ),
            )
            conduction = thermal.conduction
            conductivity = conduction === nothing ? nothing : conduction.conductivity
            isequal(conductivity, _mixed_pencil_conductivity(op, conductivity)) || throw(
                ArgumentError(
                    "distributed mixed Hall workspace contains noncanonical conductivity",
                ),
            )
            pressure_inplace = pressure.out === pressure.input
            pressure_inputs = (pressure.input,)
            pressure_outputs = pressure_inplace ? () : (pressure.out,)
            electron = (;
                gamma = closure.γ,
                inflow = thermal.faces,
                walls = thermal.walls,
                bath,
                conductivity,
                inplace = pressure_inplace,
            )
            key = _mixed_pencil_thermostat_key(thermal.thermostat, op)
            key === nothing || (electron = merge(electron, (thermostat = key,)))
        end
        all(HybridPlasmaPIC._particle_stored_zero, (physics.η, physics.ηH, physics.de2)) ||
            throw(ArgumentError("distributed mixed Hall advance requires original η=ηH=de2=0"))
        dt isa Real || throw(ArgumentError("distributed mixed Hall advance dt must be real"))
        h = HybridPlasmaPIC._require_finite_positive_real("dt", dt, T)
        opening = if source_time === nothing
            _mixed_pencil_timed_heat(thermal) && throw(
                ArgumentError("mixed Hall time-dependent heat requires an opening source_time"),
            )
            nothing
        else
            source_time isa Union{Integer,Rational,Float16,Float32,Float64} &&
                isfinite(source_time) &&
                source_time >= 0 || throw(
                ArgumentError("mixed Hall source_time must be finite and nonnegative"),
            )
            HybridPlasmaPIC._exact_rational(source_time)
        end
        floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
        control = HybridPlasmaPIC._mixed_projection_controls(T, settings...)
        for v in (out, B, ui)
            _require_mixed_components(v, 3, "magnetic advance vector")
        end
        inplace = all(c -> out[c] === B[c], 1:3)
        fields = (
            work.predicted...,
            work.stage...,
            Iterators.flatten(work.rates)...,
            work.sat.assembled...,
            _mixed_pencil_hall_arrays(work.sat.hall)...,
            _mixed_pencil_projection_fields(work.projection)...,
            _mixed_pencil_thermal_arrays(thermal)...,
        )
        storage = (
            _mixed_pencil_projection_storage(op, work.projection)...,
            _mixed_pencil_conduction_storage(conduction, op)...,
        )
        _mixed_pencil_preflight(
            op,
            ((inplace ? () : out)..., pressure_outputs...),
            (B..., n, ui..., pressure_inputs...);
            extra = fields,
            private_storage = storage,
        )
        all(x -> x >= floor, parent(n)) || throw(
            ArgumentError("distributed mixed Hall advance density must be at least nfloor"),
        )
        pressure === nothing ||
            all(>(zero(T)), parent(pressure.input)) ||
            throw(
                ArgumentError(
                    "distributed mixed Hall initial electron pressure must be strictly positive",
                ),
            )
        if thermal !== nothing
            _mixed_pencil_conduction_gate(
                thermal.conduction,
                thermal.bath_faces,
                parent(n),
                closure.γ,
                h,
                op,
                thermal.thermostat,
            )
        end
        energy = _mixed_pencil_admit_bath_energy(
            thermal === nothing ? nothing : thermal.bath_faces,
            bath_energy,
        )
        (h, control, floor, electron, inplace, work.sat.targets, work.sat.speeds, opening, energy)
    end
    # Step, projection controls, density floor, opening time and bath energy.
    return configuration[1], configuration[2], configuration[3], configuration[8], configuration[9]
end

# One RK field with a deferred failure.
function _mixed_pencil_rk_affine!(out, initial, h, divisor, rates, weights)
    return _mixed_pencil_defer(nothing) do
        affine = HybridPlasmaPIC._RK4Affine(h, divisor)
        dst, base = map(parent, out), map(parent, initial)
        for c = 1:3
            terms = map(rate -> parent(rate[c]), rates)
            for i in eachindex(dst[c], base[c])
                values = map(rate -> rate[i], terms)
                value = HybridPlasmaPIC._rk4_affine_exact(affine, base[c][i], values, weights)
                isfinite(value) || throw(
                    HybridPlasmaPIC._OpenHallRetry(
                        :affine_range,
                        "distributed mixed Hall RK field is outside grid range at component $c, owned index $i",
                    ),
                )
                dst[c][i] = value
            end
        end
    end
end

function _mixed_pencil_advance_rate!(
    out,
    pressure_rate,
    B,
    pressure,
    n,
    ui,
    physics,
    op,
    work,
    volume,
    controls,
    floor,
    source_time,
    bath_energy,
)
    # The current of this stage already holds the constraint rows of B.
    divergence = work.projection.divergence
    result, observed =
        _mixed_pencil_sat_stage!(B, n, ui, physics, op, work.sat, pressure, floor, divergence)
    thermal = _mixed_pencil_thermal_rate!(
        work.thermal,
        pressure_rate,
        n,
        ui,
        B,
        result.hall,
        physics,
        op,
        source_time,
        bath_energy,
    )
    state = _mixed_pencil_constraint_report(
        observed.rows,
        op,
        controls.state_rtol,
        controls.state_atol,
        observed.source,
    )
    project = _mixed_pencil_project_rate!(out, result.rate, B, op, work.projection, controls, state)
    raw, sat = result.hall.budget, result.budget
    projection_power = volume * project.power_change
    return (
        raw = raw.magnetic_power,
        current = raw.current_work,
        poynting = (raw.outward_poynting_low, raw.outward_poynting_high),
        identity = raw.identity_residual,
        ideal_sat = sat.ideal_sat_work,
        sat = sat.sat_work,
        assembly = sat.assembly_work,
        projection = projection_power,
        rate_power = sat.magnetic_power + projection_power,
        state_energy = volume * project.state_norm_squared / 2,
        thermal = thermal,
    )
end

function _mixed_pencil_rk_weights(h)
    sixth = HybridPlasmaPIC._exact_rational(h) / 6
    return (sixth, 2 * sixth, 2 * sixth, sixth)
end

function _mixed_pencil_advance_receipt(h, powers, stage_energy, endpoint, volume)
    coefficients = _mixed_pencil_rk_weights(h)
    integral(name) = sum(coefficients[i] * getproperty(powers[i], name) for i = 1:4)
    faces(name) =
        ntuple(side -> sum(coefficients[i] * getproperty(powers[i], name)[side] for i = 1:4), 2)
    initial = powers[1].state_energy
    raw_final, final = volume * endpoint.energy_before, volume * endpoint.energy_after
    outward, ideal_sat, sat, assembly =
        faces(:poynting), faces(:ideal_sat), faces(:sat), faces(:assembly)
    ledger = HybridPlasmaPIC._OpenHallFieldLedger(
        final - initial,
        integral(:raw),
        integral(:current),
        sum(outward),
        integral(:identity),
        sum(sat),
        sum(assembly),
        integral(:projection),
        raw_final - initial - integral(:rate_power),
        final - raw_final,
        stage_energy,
    )
    HybridPlasmaPIC._open_hall_field_ledger_valid(ledger)
    return (
        dt = h,
        magnetic_energy_before = initial,
        magnetic_energy_after = final,
        field = ledger,
        faces = (
            outward_poynting = outward,
            ideal_sat_work = ideal_sat,
            sat_work = sat,
            sat_rounding_work = map(-, sat, ideal_sat),
            assembly_work = assembly,
        ),
    )
end

"""
    advance_mixed_hall_field!(out, B, n, ui, physics, op, work, dt; projection controls...)

Advance the magnetic field by one projected RK4 step with fixed, caller-owned
density and bulk ion velocity, isothermal electrons, and the workspace's SAT.
Use independent output storage or use exactly the three input B fields in
place. The input B must satisfy the rate projection's state gate. All ranks call
with a positive representable duration and the same projection settings.
Publication waits for all four Hall and rate solves, all field projections, and
the exact magnetic work ledger. The result does not advance a clock or moments.
"""
function HybridPlasmaPIC.advance_mixed_hall_field!(
    out,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    dt;
    rtol = 100eps(T),
    atol = zero(T),
    state_rtol = 100eps(T),
    state_atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
) where {D,T}
    settings = (rtol, atol, work_rtol, work_atol, state_rtol, state_atol)
    return _mixed_pencil_single_advance!(out, B, n, ui, physics, op, work, dt, settings, nothing)
end

"""
    advance_mixed_hall_field!(out_B, out_pe, B, pe, n, ui, physics, op, work, dt; projection controls...)

Advance both the magnetic field and strictly positive scalar electron pressure
with the same RK4 stages and prescribed density and ion velocity. Use
grid-precision `EvolvingElectrons` and provide the two fixed inflow electron
pressures at workspace construction. The receipt adds exact thermal work,
signed face enthalpy, and configured conductive or boundary heat receipts.
The explicit conduction interval must satisfy its local diffusion bound on
all ranks. For an affine heat face or relaxing Robin bath, give the opening physical time as
`source_time`, a finite nonnegative integer, rational or binary floating-point
number. Its exact represented value sets the RK4 stage times. Both outputs
publish together on success.
For finite Robin baths supply `bath_energy=(low,high)` with a positive opening
energy in each finite face slot and `nothing` elsewhere. Add the corresponding
`thermal.boundary_heat.ideal_outward` to obtain each finite endpoint energy.
"""
function HybridPlasmaPIC.advance_mixed_hall_field!(
    out_B,
    out_pe,
    B,
    pe,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    dt;
    rtol = 100eps(T),
    atol = zero(T),
    state_rtol = 100eps(T),
    state_atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    source_time = nothing,
    bath_energy = nothing,
) where {D,T}
    settings = (rtol, atol, work_rtol, work_atol, state_rtol, state_atol)
    pressure = (out = out_pe, input = pe)
    return _mixed_pencil_single_advance!(
        out_B,
        B,
        n,
        ui,
        physics,
        op,
        work,
        dt,
        settings,
        pressure,
        source_time,
        bath_energy,
    )
end

# Without a controller no finer level follows, so a rejected stage is an argument error.
function _mixed_pencil_single_advance!(args...)
    try
        report, _ = _mixed_pencil_advance!(args...)
        return report
    catch err
        err isa HybridPlasmaPIC._OpenHallRetry || rethrow()
        detail = err.detail
        detail isa CartesianIndex &&
            throw(ArgumentError("mixed Hall $(err.reason) failed at owned index $detail"))
        detail isa String || rethrow()
        throw(ArgumentError(detail))
    end
end

# Return the receipt and the powers of the first stage. A later call from the same state
# passes these powers as `shared`, if no other call has replaced the first rate slot.
function _mixed_pencil_advance!(
    out,
    B,
    n,
    ui,
    physics,
    op,
    work,
    dt,
    settings,
    pressure,
    source_time = nothing,
    bath_energy = nothing;
    shared = nothing,
)
    h, controls, floor, opening, energy = _mixed_pencil_advance_preflight(
        out,
        B,
        n,
        ui,
        physics,
        op,
        work,
        dt,
        settings,
        pressure,
        source_time,
        bath_energy,
    )
    duration =
        opening === nothing && energy === nothing ? nothing : HybridPlasmaPIC._exact_rational(h)
    middle_time, final_time =
        opening === nothing ? (nothing, nothing) : (opening + duration / 2, opening + duration)
    volume = prod(HybridPlasmaPIC._exact_rational, op.dx)
    k = work.rates
    pe = pressure === nothing ? nothing : pressure.input
    pstage = _mixed_pencil_thermal_stage(work.thermal)
    kp = _mixed_pencil_thermal_rates(work.thermal)
    first = if shared === nothing
        _mixed_pencil_advance_rate!(
            k[1],
            kp[1],
            B,
            pe,
            n,
            ui,
            physics,
            op,
            work,
            volume,
            controls,
            floor,
            opening,
            energy,
        )
    else
        shared
    end
    function advance_stage(j, previous_power)
        divisor = j == 3 ? 1 : 2
        moved = _mixed_pencil_rk_affine!(work.predicted, B, h, divisor, (k[j],), (1,))
        prepared = _mixed_pencil_pressure_affine!(moved, pstage, pe, h, divisor, (kp[j],), (1,))
        projection = _mixed_pencil_project_field!(
            prepared,
            work.stage,
            work.predicted,
            op,
            work.projection,
            controls,
        )
        projection_energy = volume * (projection.energy_after - projection.energy_before)
        stage_time = j == 3 ? final_time : middle_time
        # Stage powers have already been reduced globally. The local
        # energy test therefore returns the same result on every rank.
        stage_bath =
            energy === nothing ? nothing :
            HybridPlasmaPIC._open_hall_advance_bath(
                energy,
                previous_power.thermal.bath_ledger,
                duration / divisor,
            )
        power = _mixed_pencil_advance_rate!(
            k[j+1],
            kp[j+1],
            work.stage,
            pstage,
            n,
            ui,
            physics,
            op,
            work,
            volume,
            controls,
            floor,
            stage_time,
            stage_bath,
        )
        return (energy = projection_energy, power = power)
    end
    second = advance_stage(1, first)
    third = advance_stage(2, second.power)
    fourth = advance_stage(3, third.power)
    stage_energy = second.energy + third.energy + fourth.energy
    powers = (first, second.power, third.power, fourth.power)
    combined = _mixed_pencil_rk_affine!(work.predicted, B, h, 6, k, (1, 2, 2, 1))
    endpoint = _mixed_pencil_project_field!(
        _mixed_pencil_pressure_affine!(combined, pstage, pe, h, 6, kp, (1, 2, 2, 1)),
        work.stage,
        work.predicted,
        op,
        work.projection,
        controls;
        check_state = true,
    )
    thermal =
        _mixed_pencil_thermal_receipt(work.thermal, pe, pstage, physics, powers, h, op, opening)
    report = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "completed work ledgers",
    ) do
        magnetic = _mixed_pencil_advance_receipt(h, powers, stage_energy, endpoint, volume)
        thermal === nothing ? magnetic : merge(magnetic, (; thermal))
    end
    _mixed_pencil_bath_endpoint(energy, report, work.thermal)
    _mixed_pencil_publish!(out, work.stage, 3)
    if pressure !== nothing
        copyto!(parent(pressure.out), parent(pstage))
    end
    return report, first
end

# Exact addends of one step-doubling receipt. Each value is an exact scalar
# or a (low, high) face pair, so every composed identity stays linear.
_mixed_pencil_receipt_add(a::Rational{BigInt}, b::Rational{BigInt}) = a + b
_mixed_pencil_receipt_add(a::NTuple{2,Rational{BigInt}}, b::NTuple{2,Rational{BigInt}}) =
    map(+, a, b)

# Directional bath ledger of a (possibly composed) thermal boundary receipt.
# Constant-flux faces without Robin or affine laws keep one sign per face.
function _mixed_pencil_receipt_bath(heat, faces)
    z = zero(Rational{BigInt})
    if _mixed_pencil_directional_heat(faces)
        return HybridPlasmaPIC._OpenHallBathLedger(
            heat.ideal_inward,
            heat.ideal_removed,
            heat.represented_inward,
            heat.ideal_joint_entropy,
            heat.represented_joint_entropy,
        )
    end
    return HybridPlasmaPIC._OpenHallBathLedger(
        map(x -> max(z, -x), heat.ideal_outward),
        map(x -> max(z, x), heat.ideal_outward),
        heat.represented_inward,
        z,
        z,
    )
end

_mixed_pencil_bath_endpoint(::Nothing, report, thermal) = nothing
function _mixed_pencil_bath_endpoint(opening, report, thermal)
    ledger = _mixed_pencil_receipt_bath(report.thermal.boundary_heat, thermal.bath_faces)
    return HybridPlasmaPIC._open_hall_advance_bath(opening, ledger, 1)
end

# Join two consecutive accepted advance receipts. The second call starts
# from the stored output of the first, so endpoint energies telescope.
function _mixed_pencil_compose_advance(a, b)
    keys(a) == keys(b) ||
        throw(ArgumentError("mixed Hall controller receipts must share their active channels"))
    a.magnetic_energy_after == b.magnetic_energy_before ||
        throw(ArgumentError("mixed Hall controller magnetic receipts are not consecutive"))
    report = (
        dt = a.dt,
        magnetic_energy_before = a.magnetic_energy_before,
        magnetic_energy_after = b.magnetic_energy_after,
        field = HybridPlasmaPIC._open_hall_field_add(a.field, b.field),
        faces = map(_mixed_pencil_receipt_add, a.faces, b.faces),
    )
    haskey(a, :thermal) || return report
    x, y = a.thermal, b.thermal
    keys(x) == keys(y) && x.energy_after == y.energy_before ||
        throw(ArgumentError("mixed Hall controller thermal receipts are not consecutive"))
    thermal = (
        energy_before = x.energy_before,
        energy_after = y.energy_after,
        ledger = HybridPlasmaPIC._open_hall_thermal_add(x.ledger, y.ledger),
    )
    if haskey(x, :conduction)
        conduction = HybridPlasmaPIC._open_hall_conduction_add(x.conduction, y.conduction)
        thermal = merge(thermal, (; conduction))
    end
    if haskey(x, :thermostat)
        thermostat = HybridPlasmaPIC._open_hall_thermostat_add(x.thermostat, y.thermostat)
        thermal = merge(thermal, (; thermostat))
    end
    if haskey(x, :boundary_heat)
        keys(x.boundary_heat) == keys(y.boundary_heat) ||
            throw(ArgumentError("mixed Hall controller boundary heat receipts differ in policy"))
        boundary_heat = map(_mixed_pencil_receipt_add, x.boundary_heat, y.boundary_heat)
        thermal = merge(thermal, (; boundary_heat))
    end
    return merge(report, (; thermal))
end

# Recheck the composed exact identities that a checkpoint later replays.
function _mixed_pencil_validate_composed(report, thermal_work, h, op, source_time, count)
    HybridPlasmaPIC._open_hall_field_ledger_valid(report.field)
    faces = report.faces
    report.magnetic_energy_after - report.magnetic_energy_before == report.field.delta_magnetic &&
        sum(faces.outward_poynting) == report.field.outward_poynting &&
        sum(faces.sat_work) == report.field.sat_work &&
        sum(faces.assembly_work) == report.field.assembly_work &&
        map(-, faces.sat_work, faces.ideal_sat_work) == faces.sat_rounding_work ||
        throw(ArgumentError("mixed Hall controller magnetic receipt does not close"))
    haskey(report, :thermal) || return nothing
    thermal = report.thermal
    thermal.energy_after - thermal.energy_before == thermal.ledger.delta_energy ||
        throw(ArgumentError("mixed Hall controller electron energy receipt does not close"))
    bath = if haskey(thermal, :boundary_heat)
        heat = thermal.boundary_heat
        heat.storage_defect == map(+, heat.ideal_outward, heat.represented_inward) || throw(
            ArgumentError("mixed Hall controller boundary heat identities are inconsistent"),
        )
        decoded = _mixed_pencil_receipt_bath(heat, thermal_work.bath_faces)
        decoded.outward .- decoded.inward == heat.ideal_outward || throw(
            ArgumentError("mixed Hall controller boundary heat identities are inconsistent"),
        )
        _mixed_pencil_validate_heat_ledger(
            decoded,
            thermal_work.bath_faces,
            h,
            op,
            source_time;
            count,
        )
    else
        nothing
    end
    thermostat = get(thermal, :thermostat, nothing)
    HybridPlasmaPIC._open_hall_thermal_ledger_valid(thermal.ledger, bath, thermostat)
    return nothing
end

# Local exact maxima of the coarse/fine discrepancy and its scale for the
# magnetic field, followed by the pressure pair (zero when isothermal).
function _mixed_pencil_controller_discrepancy(coarse, fine, base, pressure)
    Q = HybridPlasmaPIC._exact_rational
    z = zero(Rational{BigInt})
    measure(a, b) = maximum(splat(HybridPlasmaPIC._exact_max_difference), zip(a, b))
    largest(a, b) = Q(max(map(HybridPlasmaPIC._mixed_vector_maxabs, (a, b))...))
    a, b, s = map(v -> map(parent, v), (coarse, fine, base))
    field = (measure(a, b), largest(b, s))
    pressure === nothing && return (field..., z, z)
    a, b, s = map(v -> (parent(v),), (pressure.coarse, pressure.fine, pressure.base))
    return (field..., measure(a, b), largest(b, s))
end

function _mixed_pencil_bath_pressure_scales(faces, density, op)
    _mixed_pencil_finite_bath(faces) || return nothing
    Q = HybridPlasmaPIC._exact_rational
    z = zero(Rational{BigInt})
    global_density = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "owned finite bath face densities",
        "global finite bath face densities",
        (z, z),
        (a, b) -> map(max, a, b),
    ) do
        owned = parent(density)
        ntuple(Val(2)) do side
            HybridPlasmaPIC._open_hall_finite_bath(faces[side]) || return z
            ix = side == 1 ? 1 : op.n[1]
            return Q(maximum(selectdim(owned, 1, ix)))
        end
    end
    return ntuple(Val(2)) do side
        HybridPlasmaPIC._open_hall_finite_bath(faces[side]) || return nothing
        return global_density[side] / Q(faces[side].heat_capacity)
    end
end

# A failed stage throws on every rank: the original error where it failed and the
# agreement error elsewhere. One vote decides whether all ranks try a finer level.
# Return the shared rejection, or `nothing` when the step must fail.
function _mixed_pencil_trial_failure(err, comm)
    (err isa InterruptException || err isa OutOfMemoryError || err isa StackOverflowError) &&
        return nothing
    rejection = if err isa HybridPlasmaPIC._OpenHallRetry
        (reason = err.reason, failure = err.detail)
    elseif err isa HybridPlasmaPIC.MixedHallProjectionError
        (reason = :projection, failure = err.reason)
    else
        nothing
    end
    peer = err isa ErrorException && endswith(err.msg, "failed on another rank")
    vote = rejection !== nothing ? 1 : peer ? 0 : 2
    MPI.Allreduce(vote, MPI.MAX, comm) == 1 || return nothing
    candidate = rejection === nothing ? MPI.Comm_size(comm) : MPI.Comm_rank(comm)
    return MPI.bcast(rejection, MPI.Allreduce(candidate, MPI.MIN, comm), comm)
end

# Advance the accepted magnetic field (and evolved pressure) over `h` with the
# serial open Hall dyadic step-doubling controller. Level `L` splits `h` into
# `2^L` segments of length `δ=h/2^L`. Each segment compares one projected RK4
# step of `δ` with two of `δ/2` from the same base and accepts the fine result
# when the exact global maximum discrepancy is at most `atol+rtol*scale`.
# A level whose segment duration breaks the explicit heat bound on any rank, or
# whose discrepancy exceeds the gate, is retried at the next level. So is a trial
# that fails a projection gate, loses positive pressure, empties a finite bath or
# leaves the grid range. Other exceptions reject the step through the collective
# guards. The caller publishes only after the entire level succeeds.
function _mixed_pencil_controlled_advance!(
    B_out,
    pe_out,
    fields,
    physics,
    op,
    work,
    h,
    settings,
    source_time,
    controller,
    scratch,
    bath_initial,
)
    Q = HybridPlasmaPIC._exact_rational
    z = zero(Rational{BigInt})
    thermal = work.thermal
    n, ui = fields.n, fields.ui
    pressure = scratch.pressure
    bath_scales = _mixed_pencil_bath_pressure_scales(
        thermal === nothing ? nothing : thermal.bath_faces,
        n,
        op,
    )
    detail = nothing
    # The first half step of a rejected level is the first full step of the next one.
    repeated = nothing
    for level = 0:controller.max_levels
        delta, half = try
            HybridPlasmaPIC._open_hall_pair_duration(h, level)
        catch err
            err isa ArgumentError || rethrow()
            # `h` and `level` agree on every rank, so every rank throws here.
            throw(HybridPlasmaPIC.OpenHallControllerError(level, :duration, err))
        end
        if thermal !== nothing
            admitted = _pencil_exact_sum(
                op.comm,
                _MIXED_PENCIL_ADVANCE,
                "owned controller heat bound",
                "global controller heat bound",
                true,
                &,
            ) do
                violation = _mixed_pencil_conduction_violation(
                    thermal.conduction,
                    thermal.bath_faces,
                    parent(n),
                    physics.closure.γ,
                    delta,
                    op,
                    thermal.thermostat,
                )
                violation === nothing
            end
            if !admitted
                detail = (conduction_interval = delta, reason = :explicit_heat_bound)
                continue
            end
        end
        previous = repeated
        HybridPlasmaPIC._mpi_collective_stage(
            op.comm,
            _MIXED_PENCIL_ADVANCE,
            "controller level base",
        ) do
            _mixed_pencil_publish!(B_out, fields.B, 3)
            thermal === nothing || copyto!(parent(pe_out), parent(fields.pe))
            previous === nothing && return
            _mixed_pencil_publish!(scratch.coarse, scratch.half, 3)
            thermal === nothing || copyto!(parent(pressure.coarse), parent(pressure.half))
        end
        receipt = nothing
        error = tolerance = pressure_error = pressure_tolerance = z
        bath_opening = bath_initial
        accepted = true
        for segment = 1:(Int(1)<<level)
            start = source_time === nothing ? nothing : source_time + (segment - 1) * Q(delta)
            middle = start === nothing ? nothing : start + Q(half)
            pair(out, input) = thermal === nothing ? nothing : (out = out, input = input)
            leading, trailing, coarse_bath, fine_bath = try
                coarse, shared = if segment == 1 && previous !== nothing
                    previous, nothing
                else
                    _mixed_pencil_advance!(
                        scratch.coarse,
                        B_out,
                        n,
                        ui,
                        physics,
                        op,
                        work,
                        delta,
                        settings,
                        pair(pressure === nothing ? nothing : pressure.coarse, pe_out),
                        start,
                        bath_opening,
                    )
                end
                repeated = nothing
                # Both steps start from one state and share its first stage.
                first, _ = _mixed_pencil_advance!(
                    scratch.half,
                    B_out,
                    n,
                    ui,
                    physics,
                    op,
                    work,
                    half,
                    settings,
                    pair(pressure === nothing ? nothing : pressure.half, pe_out),
                    start,
                    bath_opening;
                    shared,
                )
                segment == 1 && (repeated = first)
                middle_bath = _mixed_pencil_bath_endpoint(bath_opening, first, thermal)
                second, _ = _mixed_pencil_advance!(
                    scratch.fine,
                    scratch.half,
                    n,
                    ui,
                    physics,
                    op,
                    work,
                    half,
                    settings,
                    pair(
                        pressure === nothing ? nothing : pressure.fine,
                        pressure === nothing ? nothing : pressure.half,
                    ),
                    middle,
                    middle_bath,
                )
                (
                    first,
                    second,
                    _mixed_pencil_bath_endpoint(bath_opening, coarse, thermal),
                    _mixed_pencil_bath_endpoint(middle_bath, second, thermal),
                )
            catch err
                rejection = _mixed_pencil_trial_failure(err, op.comm)
                rejection === nothing && rethrow()
                detail = merge((segment = segment,), rejection)
                accepted = false
                break
            end
            measured = _pencil_exact_sum(
                op.comm,
                _MIXED_PENCIL_ADVANCE,
                "owned controller discrepancy",
                "global controller discrepancy",
                (z, z, z, z),
                (a, b) -> map(max, a, b),
            ) do
                local_pressure =
                    pressure === nothing ? nothing :
                    (coarse = pressure.coarse, fine = pressure.fine, base = pe_out)
                _mixed_pencil_controller_discrepancy(
                    scratch.coarse,
                    scratch.fine,
                    B_out,
                    local_pressure,
                )
            end
            # Every rank holds the same reduced values, so acceptance and
            # rejection below are collective decisions without more messages.
            difference, scale, pressure_difference, pressure_scale = measured
            threshold = Q(controller.field_atol) + Q(controller.field_rtol) * scale
            if difference >= error
                error, tolerance = difference, threshold
            end
            if difference > threshold
                detail = (segment = segment, error = difference, tolerance = threshold)
                accepted = false
                break
            end
            if thermal !== nothing
                limit = Q(controller.pressure_atol) + Q(controller.pressure_rtol) * pressure_scale
                if pressure_difference >= pressure_error
                    pressure_error, pressure_tolerance = pressure_difference, limit
                end
                if pressure_difference > limit
                    detail =
                        (segment = segment, pressure_error = pressure_difference, tolerance = limit)
                    accepted = false
                    break
                end
            end
            if bath_scales !== nothing
                for side = 1:2
                    bath_scale = bath_scales[side]
                    bath_scale === nothing && continue
                    bath_error = bath_scale * abs(coarse_bath[side] - fine_bath[side])
                    limit =
                        Q(controller.pressure_atol) +
                        Q(controller.pressure_rtol) *
                        bath_scale *
                        max(bath_opening[side], fine_bath[side])
                    if bath_error >= pressure_error
                        pressure_error, pressure_tolerance = bath_error, limit
                    end
                    if bath_error > limit
                        detail = (
                            segment = segment,
                            bath_face = side,
                            bath_error = bath_error,
                            tolerance = limit,
                        )
                        accepted = false
                        break
                    end
                end
                accepted || break
            end
            receipt = HybridPlasmaPIC._mpi_collective_stage(
                op.comm,
                _MIXED_PENCIL_ADVANCE,
                "controller segment acceptance",
            ) do
                pair_receipt = _mixed_pencil_compose_advance(leading, trailing)
                composed =
                    receipt === nothing ? pair_receipt :
                    _mixed_pencil_compose_advance(receipt, pair_receipt)
                _mixed_pencil_publish!(B_out, scratch.fine, 3)
                thermal === nothing || copyto!(parent(pe_out), parent(pressure.fine))
                composed
            end
            bath_opening = fine_bath
        end
        accepted || continue
        return HybridPlasmaPIC._mpi_collective_stage(
            op.comm,
            _MIXED_PENCIL_ADVANCE,
            "controlled work ledgers",
        ) do
            count = Base.checked_mul(2, Int(1) << level)
            _mixed_pencil_validate_composed(receipt, thermal, h, op, source_time, count)
            _mixed_pencil_bath_endpoint(bath_initial, receipt, thermal) == bath_opening || throw(
                ArgumentError("mixed Hall finite bath endpoints differ from accepted face work"),
            )
            merge(
                receipt,
                (
                    dt = h,
                    controller = (
                        level = level,
                        segments = Int(1) << level,
                        error = error,
                        tolerance = tolerance,
                        pressure_error = pressure_error,
                        pressure_tolerance = pressure_tolerance,
                    ),
                ),
            )
        end
    end
    throw(HybridPlasmaPIC.OpenHallControllerError(controller.max_levels, :trial_limit, detail))
end
