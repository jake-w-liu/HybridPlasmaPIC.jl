const _AdaptiveYeeHybridIon{T} =
    NamedTuple{(:position, :velocity, :charge, :mass),Tuple{NTuple{3,T},NTuple{3,T},T,T}}

include("adaptive_yee_hybrid_pressure.jl")
include("adaptive_yee_hybrid_local_ions.jl")

function _ayhy_require_complex(operator, coupling)
    a, b = operator.topology, coupling.topology
    all(a.periodic_axes) ||
        throw(ArgumentError("adaptive Yee hybrid step requires all axes to be periodic"))
    a === b && return nothing
    same_complex =
        _ams_same_topology(a, b) &&
        a.cell_volumes == b.cell_volumes &&
        a.cell_faces == b.cell_faces &&
        length(a.faces) == length(b.faces)
    same_complex || throw(ArgumentError("adaptive Yee hybrid step requires matching complexes"))
    for (left, right) in zip(a.faces, b.faces)
        left.axis == right.axis &&
            left.lower == right.lower &&
            left.upper == right.upper &&
            left.cells == right.cells &&
            left.edges == right.edges ||
            throw(ArgumentError("adaptive Yee hybrid step requires matching oriented faces"))
    end
    return nothing
end

function _ayhy_ions(coupling, input, ::Type{T}) where {T}
    Base.require_one_based_indexing(input)
    ions = Vector{_AdaptiveYeeHybridIon{T}}(undef, length(input))
    for i in eachindex(ions)
        ion = input[i]
        ion isa _AdaptiveYeeHybridIon{T} ||
            throw(ArgumentError("adaptive Yee hybrid requires named mesh-precision ion records"))
        _ayc_ion_state_valid(ion.position, ion.velocity, ion.charge, ion.mass) ||
            throw(ArgumentError("adaptive Yee hybrid ions require finite state and positive mass"))
        _camr_locate(coupling.mesh, map(_exact_rational, ion.position))
        ions[i] = ion
    end
    return ions
end

function _ayhy_move_and_deposit(
    coupling::AdaptiveYeeCoupling{T},
    electric::Vector{_CompositeQ},
    magnetic::Vector{_CompositeQ},
    ions::Vector{_AdaptiveYeeHybridIon{T}},
    density,
    controls,
    friction,
) where {T}
    # The trial midpoint, zero-step input copy and electric conversion are
    # detached exact vectors. Admit the shared fields before the per-ion loop.
    topology = coupling.topology
    e = _ayt_values(electric, length(topology.edges))
    b = _ayt_values(magnetic, length(topology.faces))
    species = _ayhy_species_totals(friction)
    fields = _ayhy_ion_fields(friction, e)
    if controls.local_schedule !== nothing && !iszero(controls.h)
        segments, local_deposit =
            _ayhy_move_local_ions(coupling, fields, b, ions, density, controls, species)
        return segments, (; local_deposit..., species)
    end
    orbits = map(eachindex(ions)) do i
        start = map(_exact_rational, ions[i].position)
        field = _ayhy_ion_field(fields, i)
        return _ayc_ion_orbit_prepared(coupling, field, b, ions[i], start, controls)
    end
    paths = AdaptiveYeeTrajectory[orbit.trajectory for orbit in orbits]
    deposited = (; _ayhy_deposit_density(coupling, paths, density, species)..., species)
    if controls.local_schedule !== nothing
        steps = (counts = fill(1, length(ions)), durations = fill(controls.stored_dt, length(ions)))
        deposited = (; deposited..., ion_substeps = steps)
    end
    return orbits, deposited
end

function _ayhy_trial(
    operator::AdaptiveYeeHallInduction{T},
    coupling::AdaptiveYeeCoupling{T},
    before::Vector{_CompositeQ},
    ions::Vector{_AdaptiveYeeHybridIon{T}},
    electric::Vector{T},
    density,
    pressure,
    controls,
    friction,
) where {T}
    topology = operator.topology
    h = controls.h::_CompositeQ
    exact_electric = map(_exact_rational, electric)
    increment = -h * adaptive_yee_curl(topology, exact_electric)
    magnetic = before + increment
    midpoint = (before + magnetic) / 2
    ampere = _ayhi_ampere(operator, midpoint)
    ohmic = _ayhy_resistive_field(operator, ampere, friction)
    # Ion-electron friction uses the same gathered resistive electric
    # cochain with opposite sign. The full cochain still drives Faraday.
    # Several species also feel the exchange of momentum in each leaf.
    ion_electric = ohmic === nothing ? exact_electric : exact_electric - ohmic.electric
    orbits, deposited =
        _ayhy_move_and_deposit(coupling, ion_electric, midpoint, ions, density, controls, friction)
    exchange = _ayhy_ion_exchange(operator, deposited.species, ampere, h)
    current = deposited.current

    # Use the original weak-current Hall row on the very same accepted paths.
    rate = current.impulse / h
    ion_current = _ayhi_reconstruct_ion_current(operator, rate)
    ideal = _ayhi_ideal_induction(
        operator,
        midpoint,
        deposited.inverse_density,
        nothing,
        ion_current,
        ampere,
    )
    hall = _ayhi_complete_induction(operator, ideal, ampere, ohmic)
    pressure_exchange = _ayhy_pressure_exchange(pressure, topology, current, ampere.current_load, h)
    target =
        pressure_exchange === nothing ? hall.electric : hall.electric + pressure_exchange.electric
    pressure_rate =
        pressure_exchange === nothing ? nothing : get(pressure_exchange, :magnetic_rate, nothing)
    magnetic_rate =
        pressure_rate === nothing ? hall.magnetic_rate : hall.magnetic_rate + pressure_rate
    edge_residual = exact_electric - target
    face_residual = increment - h * magnetic_rate
    return (;
        magnetic,
        midpoint,
        orbits,
        current,
        hall,
        target,
        pressure = pressure_exchange,
        ideal_electric = ideal.electric,
        ohmic,
        exchange,
        exact_electric,
        ion_electric,
        edge_residual,
        face_residual,
        deposited.density_result,
        ion_substeps = get(deposited, :ion_substeps, nothing),
    )
end

function _ayhy_within_tolerances(trial, edge_tolerance, face_tolerance)
    exchange = trial.exchange
    return _ayhi_maxabs(trial.edge_residual) <= edge_tolerance &&
           _ayhi_maxabs(trial.face_residual) <= face_tolerance &&
           (exchange === nothing || exchange.largest <= edge_tolerance)
end

function _ayhy_accepted_ions(
    topology,
    before::Vector{_AdaptiveYeeHybridIon{T}},
    orbits::Vector,
) where {T}
    length(before) == length(orbits) ||
        throw(DimensionMismatch("adaptive Yee hybrid orbits differ from the ion inventory"))
    after = Vector{_AdaptiveYeeHybridIon{T}}(undef, length(before))
    lengths = map(_exact_rational, topology.L)
    for i in eachindex(before)
        ion, orbit = before[i], orbits[i]
        path = orbit.trajectory
        finish = map(orbit.position, orbit.winding, lengths) do coordinate, winding, period
            return _exact_rational(coordinate) + winding * period
        end
        path.start == map(_exact_rational, ion.position) &&
            path.finish == finish &&
            path.charge == _exact_rational(ion.charge) ||
            throw(ArgumentError("adaptive Yee hybrid path differs from its stored ion endpoints"))
        after[i] = (; orbit.position, orbit.velocity, ion.charge, ion.mass)
    end
    return after
end

function _ayhy_ion_work(orbits)
    kinetic_before = kinetic_after = ion_electric_work = zero(_CompositeQ)
    velocity_residual_work = drift_residual_work = zero(_CompositeQ)
    for orbit in orbits
        receipt = orbit.receipt
        kinetic_before += receipt.kinetic_before
        kinetic_after += receipt.kinetic_after
        ion_electric_work += receipt.electric_work
        velocity_residual_work += receipt.velocity_residual_work
        drift_residual_work += receipt.drift_residual_work
    end
    return (;
        kinetic_before,
        kinetic_after,
        kinetic_change = kinetic_after - kinetic_before,
        ion_electric_work,
        velocity_residual_work,
        drift_residual_work,
    )
end

function _ayhy_work(operator, before::Vector{_CompositeQ}, accepted, h::_CompositeQ)
    topology, magnetic_mass = operator.topology, operator._hodge.magnetic
    magnetic_energy_before = _ayh_square(magnetic_mass, before) / 2
    steps = accepted.ion_substeps
    ion =
        steps === nothing ? _ayhy_ion_work(accepted.orbits) :
        _ayhy_local_ion_work(accepted.orbits, steps)
    applied_ion_work = _ayh_dot(accepted.current.impulse, accepted.ion_electric)
    face_residual_work = edge_residual_work = ideal_ion_work = zero(_CompositeQ)
    magnetic_energy_after = magnetic_energy_before
    magnetic_applied_work = zero(_CompositeQ)
    joule_work = magnetic_loss = zero(_CompositeQ)
    exchange = accepted.exchange
    exchange_work = exchange === nothing ? zero(_CompositeQ) : exchange.ion_work
    exchange_residual_work = exchange === nothing ? zero(_CompositeQ) : exchange.residual_work
    pressure = accepted.pressure
    pressure_work = pressure === nothing ? zero(_CompositeQ) : pressure.ion_work
    pressure_magnetic_work = _ayhy_pressure_magnetic_work(pressure)
    pressure_change = pressure === nothing ? zero(_CompositeQ) : pressure.energy_change
    if accepted.hall !== nothing
        hall = accepted.hall
        accepted.face_residual == -h * adaptive_yee_curl(topology, accepted.edge_residual) ||
            throw(ArgumentError("adaptive Yee hybrid edge and face residuals disagree"))
        magnetic = accepted.magnetic::Vector{_CompositeQ}
        curl = adaptive_yee_curl(topology, accepted.exact_electric)
        all(i -> magnetic[i] - before[i] == -h * curl[i], eachindex(before, magnetic, curl)) ||
            throw(ArgumentError("adaptive Yee hybrid magnetic increment differs from applied curl"))
        magnetic_energy_after = _ayh_square(magnetic_mass, accepted.magnetic) / 2
        face_residual_work =
            _ayh_dot(_ayh_apply(magnetic_mass, accepted.midpoint), accepted.face_residual)
        # The accepted impulse is h times the weak ion edge current rate.
        impulse = accepted.current.impulse
        edge_residual_work = _ayh_dot(impulse, accepted.edge_residual)
        ideal_ion_work = _ayh_dot(impulse, accepted.ideal_electric)
        ohmic = accepted.ohmic
        ohmic === nothing || (joule_work = magnetic_loss = h * ohmic.power)
        if exchange !== nothing
            joule_work = sum(exchange.heat)
            joule_work == magnetic_loss - exchange_work + exchange_residual_work ||
                throw(ArgumentError("adaptive Yee ion friction works and heat do not pair"))
        end
        magnetic_applied_work = -h * _ayh_dot(hall.current_load, accepted.exact_electric)
        pressure === nothing ||
            pressure_magnetic_work == -h * _ayh_dot(hall.current_load, pressure.electric) ||
            throw(ArgumentError("adaptive Yee pressure work differs on the Ampère current"))
        h * hall.magnetic_energy_rate == -ideal_ion_work - magnetic_loss ||
            throw(ArgumentError("adaptive Yee hybrid ideal Hall and ion powers do not pair"))
    else
        accepted.magnetic == before && all(iszero, accepted.current.impulse) ||
            throw(ArgumentError("adaptive Yee hybrid zero step changed flux or deposited impulse"))
    end

    magnetic_energy_change = magnetic_energy_after - magnetic_energy_before
    total_energy_change = magnetic_energy_change + ion.kinetic_change
    orbit_residual_work = ion.velocity_residual_work + ion.drift_residual_work
    field_residual_work = face_residual_work + edge_residual_work
    ion.ion_electric_work ==
    applied_ion_work + exchange_work ==
    ideal_ion_work + pressure_work + edge_residual_work + exchange_work &&
        ion.kinetic_change == ion.ion_electric_work + orbit_residual_work &&
        magnetic_energy_change ==
        magnetic_applied_work ==
        face_residual_work - ideal_ion_work - magnetic_loss + pressure_magnetic_work &&
        total_energy_change + pressure_change + joule_work ==
        field_residual_work + orbit_residual_work + exchange_residual_work ||
        throw(ArgumentError("adaptive Yee hybrid step violated its exact coupled work identity"))
    work = (;
        magnetic_energy_before,
        magnetic_energy_after,
        magnetic_energy_change,
        magnetic_applied_work,
        ion...,
        ideal_ion_work,
        face_residual_work,
        edge_residual_work,
        total_energy_change,
    )
    return work, joule_work
end

function _ayhy_result(
    operator,
    before,
    ions,
    electric,
    accepted,
    dt,
    h,
    iterations,
    tolerances,
    leaf_joule_work::Bool,
)
    topology = operator.topology
    adaptive_yee_divergence(topology, accepted.magnetic) ==
    adaptive_yee_divergence(topology, before) ||
        throw(ArgumentError("adaptive Yee hybrid step changed magnetic divergence"))
    steps = accepted.ion_substeps
    final_ions =
        steps === nothing ? _ayhy_accepted_ions(topology, ions, accepted.orbits) :
        _ayhy_accepted_local_ions(topology, ions, accepted.orbits, steps)
    current = accepted.current
    _ams_continuity(topology, current.charge_before, current.charge_after, current.impulse)
    work, joule_work = _ayhy_work(operator, before, accepted, h)
    receipt = (;
        dt,
        iterations,
        coupled_evaluations = iszero(iterations) ? 0 : Base.checked_add(iterations, 1),
        tolerances...,
        max_edge_residual = accepted.edge_residual === nothing ? nothing :
                            _ayhi_maxabs(accepted.edge_residual),
        max_face_residual = accepted.face_residual === nothing ? nothing :
                            _ayhi_maxabs(accepted.face_residual),
        work...,
    )
    result = (; electric, accepted.magnetic, ions = final_ions, accepted.orbits, current, receipt)
    steps === nothing || (result = (; result..., ion_substeps = steps))
    density = accepted.density_result
    density === nothing || (result = (; result..., density...))
    pressure = accepted.pressure
    if pressure isa _AdaptiveYeePressureExchange
        pressure_receipt = _AdaptiveYeePressureReceipt((
            values(pressure)...,
            work.total_energy_change + pressure.energy_change,
        ))
        result = (; result..., electron_pressure = pressure_receipt)
    elseif pressure !== nothing
        coupled_energy_change = work.total_energy_change + pressure.energy_change
        adiabatic = _AdaptiveYeeAdiabaticReceipt((values(pressure)..., coupled_energy_change))
        result = (; result..., electron_adiabatic = adiabatic)
    end
    operator._resistivity === nothing && return result
    ohmic = accepted.ohmic
    resistive_electric =
        ohmic === nothing ? fill(zero(_CompositeQ), length(electric)) : ohmic.electric
    result = (; result..., ohmic = (; electric = resistive_electric, joule_work))
    exchange = accepted.exchange
    if exchange !== nothing
        ion_exchange = (; exchange.ion_work, exchange.residual_work)
        result = (; result..., ion_exchange)
    end
    leaf_joule_work || return result
    hall = accepted.hall
    deposited =
        exchange !== nothing ? exchange.heat :
        hall === nothing ? fill(zero(_CompositeQ), length(topology.addresses)) :
        _ayhi_leaf_joule_work(operator, hall.current, h)
    sum(deposited; init = zero(_CompositeQ)) == joule_work ||
        throw(ArgumentError("adaptive Yee hybrid leaf Joule work differs from its field ledger"))
    return (; result..., leaf_joule_work = deposited)
end

function _ayhy_electron_flow(
    operator,
    coupling,
    density::AdaptiveYeePathIonDensity,
    magnetic_before,
    magnetic_after,
    current,
    dt,
    electric,
)
    iszero(dt) && return nothing
    topology = operator.topology
    background = _ayhy_prepare_density(operator, density)
    nodal_volume, fixed = _ayhy_electron_nodal_geometry(coupling, background)
    number_before, number_after = _ayhy_electron_numbers(current, fixed)
    b0 = _ayhi_magnetic_values(operator, magnetic_before)
    midpoint = (b0 + magnetic_after) / 2
    ampere = _ayhi_ampere_load(operator, midpoint)
    ampere_impulse = _exact_rational(dt) * ampere.current_load
    electron_number_impulse =
        _ayhy_electron_impulse(topology, current, number_before, number_after, ampere_impulse)
    field = _ayt_values(electric, length(topology.edges))
    ion = _ayh_dot(current.impulse, field)
    magnetic = -_ayh_dot(ampere_impulse, field)
    electron = -_ayh_dot(electron_number_impulse, field)
    ion + magnetic + electron == 0 ||
        throw(ArgumentError("adaptive Yee electron flow violated its exact edge work pairing"))
    return (;
        dt,
        nodal_volume,
        number_before,
        number_after,
        ion_impulse = copy(current.impulse),
        ampere_impulse,
        electron_number_impulse,
        work = (; ion, magnetic, electron),
    )
end

"""
    adaptive_yee_hybrid_step(operator, coupling, magnetic, ions, ion_charge_density, dt;
                             edge_atol, face_atol, position_atol, velocity_atol,
                             max_iterations, max_orbit_iterations, electron_pressure=nothing,
                             electron_entropy=nothing, electron_flow=false,
                             electron_work_field=nothing, leaf_joule_work=false)

Return one coupled Hall and nonrelativistic ion step on matching fixed,
fully periodic adaptive Yee complexes. Provide one-based ion records
`(position, velocity, charge, mass)` in mesh precision. Pass strictly positive
prescribed charge density or `AdaptiveYeePathIonDensity` for a positive
background plus live ion path residence. The four tolerances have electric line
integral, magnetic flux, length and speed units, respectively. Return
detached stored ions and electric edge values, exact magnetic fluxes, the
accepted orbits and deposited current, and the signed exact work receipt.
A resistive operator uses the full electric field in Faraday and the
electron-ion friction correction in the ion kick. Its result adds the
resistive electric cochain and Joule work in `ohmic`. When the path ion
density names several ion species, each one feels its own friction, and
`ion_exchange` holds the work of its difference from the common friction.
Set `leaf_joule_work=true` to retain the exact Joule work in each canonical leaf.
With path ion density, `ion_substeps` caps the local dyadic intervals for
ion trajectories. Each accepted pressure and Ohmic row uses their summed
current over the same macro midpoint.
An optional positive `electron_pressure` coefficient selects the conservative
barotropic law `p=electron_pressure*n²/2` with path ion density and ideal Hall.
Pass a positive extensive nodal `electron_entropy` vector for the γ=2
adiabatic closure. With ideal Hall, use `electron_adiabatic.entropy_after` for
the next step. A resistive step deposits its exact leaf Joule work after the
adiabatic solve and returns the heated tracer in
`electron_adiabatic_heat.entropy_after`.
With path ion density, `electron_flow=true` adds the accepted electron number
impulse and its signed ion, magnetic and electron work against the accepted
electric cochain. Supply `electron_work_field` to pair against a different
oriented electric cochain on the same mesh. A zero step rematerializes the
stationary charge and returns no flow interval. Inputs are read-only.
"""
function adaptive_yee_hybrid_step(
    operator::AdaptiveYeeHallInduction{T},
    coupling::AdaptiveYeeCoupling{T},
    magnetic::AbstractVector,
    ions::AbstractVector,
    ion_charge_density,
    dt::_AycScalar;
    electron_pressure = nothing,
    electron_entropy::Union{Nothing,AbstractVector} = nothing,
    electron_flow::Bool = false,
    electron_work_field::Union{Nothing,AbstractVector} = nothing,
    leaf_joule_work::Bool = false,
    ion_substeps::Union{Nothing,Integer} = nothing,
    kwargs...,
) where {T}
    flow_requested = electron_flow || electron_work_field !== nothing
    flow_requested &&
        !(ion_charge_density isa AdaptiveYeePathIonDensity) &&
        throw(ArgumentError("adaptive Yee electron flow requires path ion density"))
    coefficient = _ayhy_pressure_coefficient(electron_pressure)
    electron_entropy === nothing ||
        coefficient === nothing ||
        throw(
            ArgumentError("adaptive Yee adiabatic and barotropic pressure are mutually exclusive"),
        )
    pressure = electron_entropy === nothing ? coefficient : electron_entropy
    adiabatic_joule = electron_entropy !== nothing && operator._resistivity !== nothing
    solved = _ayhy_step(
        operator,
        coupling,
        magnetic,
        ions,
        ion_charge_density,
        dt,
        pressure;
        leaf_joule_work = leaf_joule_work || adiabatic_joule,
        ion_substeps,
        kwargs...,
    )
    if adiabatic_joule
        heater = _ayhym_adiabatic_heating(solved, coupling, nothing, nothing)
        solved = (; solved..., electron_adiabatic_heat = heater)
    end
    flow_requested || return solved
    field = electron_work_field === nothing ? solved.electric : electron_work_field
    flow = _ayhy_electron_flow(
        operator,
        coupling,
        ion_charge_density,
        magnetic,
        solved.magnetic,
        solved.current,
        solved.receipt.dt,
        field,
    )
    return (; solved..., electron_flow = flow)
end

function _ayhy_step(
    operator::AdaptiveYeeHallInduction{T},
    coupling::AdaptiveYeeCoupling{T},
    magnetic::AbstractVector,
    ions::AbstractVector,
    ion_charge_density,
    dt::_AycScalar,
    pressure_input::Union{Nothing,_CompositeQ,_AdaptiveYeeBarotropicPressure{T},AbstractVector};
    edge_atol::_AycScalar,
    face_atol::_AycScalar,
    position_atol::_AycScalar,
    velocity_atol::_AycScalar,
    max_iterations::Integer,
    max_orbit_iterations::Integer,
    leaf_joule_work::Bool = false,
    ion_substeps::Union{Nothing,Integer} = nothing,
) where {T}
    _amv_mode(T)
    _ayhy_require_complex(operator, coupling)
    leaf_joule_work &&
        operator._resistivity === nothing &&
        throw(ArgumentError("adaptive Yee hybrid leaf Joule work requires resistivity"))
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("adaptive Yee hybrid step requires finite nonnegative dt"))
    stored_dt =
        iszero(dt) ? (signbit(dt) ? -zero(T) : zero(T)) : _from_exact(T, _exact_rational(dt))
    isfinite(stored_dt) && (iszero(dt) || !iszero(stored_dt)) ||
        throw(ArgumentError("adaptive Yee hybrid dt is outside represented range"))
    tolerance_inputs = (edge_atol, face_atol, position_atol, velocity_atol)
    all(x -> isfinite(x) && x >= 0, tolerance_inputs) ||
        throw(ArgumentError("adaptive Yee hybrid step requires finite nonnegative tolerances"))
    1 <= max_iterations < typemax(Int) && 1 <= max_orbit_iterations < typemax(Int) ||
        throw(ArgumentError("adaptive Yee hybrid iteration limits must be in 1:(typemax(Int)-1)"))
    edge_tolerance, face_tolerance, position_tolerance, velocity_tolerance =
        map(_exact_rational, tolerance_inputs)
    tolerances = (; edge_tolerance, face_tolerance, position_tolerance, velocity_tolerance)
    h = _exact_rational(stored_dt)
    ion_substeps !== nothing &&
        !(ion_charge_density isa AdaptiveYeePathIonDensity) &&
        throw(ArgumentError("adaptive Yee local ions require path ion density"))
    local_schedule = _ayhy_local_ion_schedule(coupling, stored_dt, ion_substeps)
    orbit_limit = Int(max_orbit_iterations)
    local_intervals = if local_schedule === nothing || iszero(h)
        nothing
    else
        _ayhy_local_ion_intervals(
            T,
            local_schedule,
            h,
            position_tolerance,
            velocity_tolerance,
            orbit_limit,
        )
    end
    orbit_controls = (;
        stored_dt,
        h,
        position_tolerance,
        velocity_tolerance,
        limit = orbit_limit,
        local_schedule,
        local_intervals,
    )

    before = collect(_ayhi_magnetic_values(operator, magnetic))
    density = _ayhy_prepare_density(operator, ion_charge_density)
    pressure_input !== nothing &&
        !(pressure_input isa AbstractVector) &&
        operator._resistivity !== nothing &&
        throw(ArgumentError("adaptive Yee barotropic pressure requires ideal Hall"))
    pressure = _ayhy_pressure_form(coupling, density, pressure_input)
    input = _ayhy_ions(coupling, ions, T)
    friction = if density isa _AdaptiveYeePathBackground
        _ayhy_require_species(density.species, input)
        _ayhy_ion_friction(operator, density.species, density.values)
    else
        nothing
    end
    electric = fill!(Vector{T}(undef, length(operator.topology.edges)), zero(T))
    if iszero(h)
        exact_electric = map(_exact_rational, electric)
        orbits, deposited = _ayhy_move_and_deposit(
            coupling,
            exact_electric,
            before,
            input,
            density,
            orbit_controls,
            friction,
        )
        accepted = (;
            magnetic = before,
            orbits,
            deposited.current,
            hall = nothing,
            pressure = _ayhy_pressure_exchange(
                pressure,
                operator.topology,
                deposited.current,
                nothing,
                h,
            ),
            ideal_electric = exact_electric,
            ohmic = nothing,
            exchange = _ayhy_stationary_exchange(friction),
            exact_electric,
            ion_electric = exact_electric,
            edge_residual = nothing,
            face_residual = nothing,
            deposited.density_result,
            ion_substeps = get(deposited, :ion_substeps, nothing),
        )
        return _ayhy_result(
            operator,
            before,
            input,
            electric,
            accepted,
            stored_dt,
            h,
            0,
            tolerances,
            leaf_joule_work,
        )
    end

    limit = Int(max_iterations)
    proposed = Vector{T}(undef, length(electric))
    for iteration = 1:limit
        trial = _ayhy_trial(
            operator,
            coupling,
            before,
            input,
            electric,
            density,
            pressure,
            orbit_controls,
            friction,
        )
        if _ayhy_within_tolerances(trial, edge_tolerance, face_tolerance)
            return _ayhy_result(
                operator,
                before,
                input,
                electric,
                trial,
                stored_dt,
                h,
                iteration,
                tolerances,
                leaf_joule_work,
            )
        end

        iteration == limit && break
        for i in eachindex(electric)
            value = _from_exact(T, trial.target[i])
            isfinite(value) ||
                throw(OverflowError("adaptive Yee hybrid electric edge $i overflows"))
            proposed[i] = value
        end
        next_friction = _ayhy_next_friction(friction, trial.exchange)
        proposed == electric &&
            _ayhy_same_friction(next_friction, friction) &&
            throw(ErrorException("adaptive Yee hybrid step stagnated above tolerance"))
        electric, proposed, friction = proposed, electric, next_friction
    end
    throw(ErrorException("adaptive Yee hybrid step did not converge within its iteration limit"))
end
