const _MIXED_PENCIL_ADVANCE = "Distributed mixed Hall advance"

struct DistributedMixedHallStepWorkspace{S,P,R,H}
    sat::S
    projection::P
    predicted::NTuple{3,R}
    stage::NTuple{3,R}
    rates::NTuple{4,NTuple{3,R}}
    thermal::H
end

"""
    distributed_mixed_hall_step_workspace(op; targets, sat_speeds,
                                          electron_inflow_pressure=nothing,
                                          electron_outward_heat_flux=nothing,
                                          electron_thermal_bath=nothing,
                                          electron_conductivity=nothing)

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
capped field-aligned conduction on the actual RK-stage magnetic field.
Each `electron_thermal_bath` face
accepts `nothing`, `(coefficient, temperature)` or `(outward_flux,)` as a
named tuple with the documented keys. The outward flux can be affine,
`(outward_flux=(intercept=..., slope=...),)`. Configure at most one law per face.
"""
function HybridPlasmaPIC.distributed_mixed_hall_step_workspace(
    op::DistributedMixedShockOperators{D,T};
    targets = ((zero(T), zero(T)), (zero(T), zero(T))),
    sat_speeds = (zero(T), zero(T)),
    electron_inflow_pressure = nothing,
    electron_outward_heat_flux = nothing,
    electron_thermal_bath = nothing,
    electron_conductivity = nothing,
) where {D,T}
    inflow, bath, conductivity = _agree_configuration(op.comm, _MIXED_PENCIL_ADVANCE) do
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
        faces, bath, conductivity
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
            _mixed_pencil_thermal_workspace(op, inflow, bath, conductivity),
        )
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
            _mixed_pencil_inflow_pressure(thermal.faces, T)
            bath = HybridPlasmaPIC._open_hall_bath_faces(thermal.bath_faces, T; allow_affine = true)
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
                bath,
                conductivity,
                inplace = pressure_inplace,
            )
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
            )
        end
        (h, control, floor, electron, inplace, work.sat.targets, work.sat.speeds, opening)
    end
    h, control = configuration[1], configuration[2]
    from_exact = HybridPlasmaPIC._from_exact
    return h,
    (
        rtol = from_exact(T, control.rtol),
        atol = from_exact(T, control.atol),
        work_rtol = from_exact(T, control.work_rtol),
        work_atol = from_exact(T, control.work_atol),
        maxiter = control.maxiter,
    ),
    (
        state_rtol = from_exact(T, control.state_rtol),
        state_atol = from_exact(T, control.state_atol),
    ),
    last(configuration)
end

function _mixed_pencil_rk_affine!(out, initial, h, divisor, rates, weights, op)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "exact RK affine stage",
    ) do
        affine = HybridPlasmaPIC._RK4Affine(h, divisor)
        dst, base = map(parent, out), map(parent, initial)
        for c = 1:3
            terms = map(rate -> parent(rate[c]), rates)
            for i in eachindex(dst[c], base[c])
                values = map(rate -> rate[i], terms)
                value = HybridPlasmaPIC._rk4_affine_exact(affine, base[c][i], values, weights)
                isfinite(value) || throw(
                    ArgumentError(
                        "distributed mixed Hall RK field is outside grid range at component $c, owned index $i",
                    ),
                )
                dst[c][i] = value
            end
        end
    end
    return out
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
    options,
    source_time,
)
    result = _mixed_pencil_sat_stage!(out, B, n, ui, physics, op, work.sat; pressure)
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
    )
    project =
        HybridPlasmaPIC.project_mixed_rate!(out, result.rate, B, op, work.projection; options...)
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
    maxiter = 200,
) where {D,T}
    settings = (rtol, atol, work_rtol, work_atol, state_rtol, state_atol, maxiter)
    return _mixed_pencil_advance!(out, B, n, ui, physics, op, work, dt, settings, nothing)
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
    maxiter = 200,
    source_time = nothing,
) where {D,T}
    settings = (rtol, atol, work_rtol, work_atol, state_rtol, state_atol, maxiter)
    pressure = (out = out_pe, input = pe)
    return _mixed_pencil_advance!(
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
    )
end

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
)
    h, field_options, state_options, opening = _mixed_pencil_advance_preflight(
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
    )
    middle_time, final_time = if opening === nothing
        nothing, nothing
    else
        interval = HybridPlasmaPIC._exact_rational(h)
        opening + interval / 2, opening + interval
    end
    rate_options = merge(field_options, state_options)
    volume = prod(HybridPlasmaPIC._exact_rational, op.dx)
    k = work.rates
    pe = pressure === nothing ? nothing : pressure.input
    pstage = _mixed_pencil_thermal_stage(work.thermal)
    kp = _mixed_pencil_thermal_rates(work.thermal)
    first = _mixed_pencil_advance_rate!(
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
        rate_options,
        opening,
    )
    later = ntuple(Val(3)) do j
        divisor = j == 3 ? 1 : 2
        _mixed_pencil_rk_affine!(work.predicted, B, h, divisor, (k[j],), (1,), op)
        _mixed_pencil_pressure_affine!(pstage, pe, h, divisor, (kp[j],), (1,), op)
        projection = HybridPlasmaPIC.project_mixed_field!(
            work.stage,
            work.predicted,
            op,
            work.projection;
            field_options...,
        )
        energy = volume * (projection.energy_after - projection.energy_before)
        stage_time = j == 3 ? final_time : middle_time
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
            rate_options,
            stage_time,
        )
        return (; energy, power)
    end
    stage_energy = sum(s -> s.energy, later)
    powers = (first, map(s -> s.power, later)...)
    _mixed_pencil_rk_affine!(work.predicted, B, h, 6, k, (1, 2, 2, 1), op)
    _mixed_pencil_pressure_affine!(pstage, pe, h, 6, kp, (1, 2, 2, 1), op)
    endpoint = HybridPlasmaPIC.project_mixed_field!(
        work.stage,
        work.predicted,
        op,
        work.projection;
        field_options...,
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
    _mixed_pencil_publish!(out, work.stage, 3)
    if pressure !== nothing
        copyto!(parent(pressure.out), parent(pstage))
    end
    return report
end
