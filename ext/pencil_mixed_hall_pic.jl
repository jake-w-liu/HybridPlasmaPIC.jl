const _MIXED_PENCIL_PIC = "Distributed mixed Hall PIC"

const _MixedPencilHeatPhase =
    @NamedTuple{elapsed::Rational{BigInt}, cumulative::HybridPlasmaPIC._OpenHallBathLedger}

mutable struct _MixedPencilPICState{T,F,P,R,H,S}
    const time::T
    const step::Int
    const fields::F
    const species::P
    const totals::HybridPlasmaPIC._OpenHallExchange
    const reservoir_phase::R
    const report::Union{Nothing,NamedTuple}
    const heat_phase::H
    const thermostat_cumulative::S
end

function _mixed_pencil_validate_thermostat_history(thermal, field, cumulative, step)
    active = _mixed_pencil_has_thermostat(thermal)
    active == (cumulative !== nothing) || throw(
        ArgumentError("mixed Hall accepted thermostat history differs from its pressure policy"),
    )
    active || return nothing
    last =
        field === nothing ? HybridPlasmaPIC._OpenHallThermostatLedger() : field.thermal.thermostat
    history = HybridPlasmaPIC._OpenHallThermostatHistory(last, cumulative)
    return HybridPlasmaPIC._open_hall_validate_thermostat_history(thermal.thermostat, history, step)
end

_mixed_pencil_heat_opening(::Nothing, reservoir_phase) = nothing
function _mixed_pencil_heat_opening(heat::_MixedPencilHeatPhase, reservoir_phase)
    reservoir_phase === nothing && return heat.elapsed
    heat.elapsed == reservoir_phase.elapsed ||
        throw(ArgumentError("mixed Hall boundary heat and reservoir clocks differ"))
    return reservoir_phase.elapsed
end

_mixed_pencil_directional_ledger(heat) = HybridPlasmaPIC._OpenHallBathLedger(
    heat.ideal_inward,
    heat.ideal_removed,
    heat.represented_inward,
    heat.ideal_joint_entropy,
    heat.represented_joint_entropy,
)

function _mixed_pencil_validate_bath_energies(faces, last, cumulative)
    energies = HybridPlasmaPIC._open_hall_finite_bath_energies(faces, cumulative)
    energies === nothing && return nothing
    for (side, energy) in enumerate(energies)
        energy === nothing && continue
        opening = energy - HybridPlasmaPIC._open_hall_bath_face_work(last, side)
        energy > 0 && opening > 0 ||
            throw(ArgumentError("mixed Hall finite baths need positive accepted endpoint energies"))
    end
    return energies
end

_mixed_pencil_next_heat(::Nothing, field, reservoir_phase, thermal, op) = nothing
function _mixed_pencil_next_heat(
    heat::_MixedPencilHeatPhase,
    field,
    reservoir_phase,
    thermal::_MixedPencilThermalWork,
    op,
)
    last = _mixed_pencil_directional_ledger(field.thermal.boundary_heat)
    proposed = (
        elapsed = heat.elapsed + HybridPlasmaPIC._exact_rational(field.dt),
        cumulative = HybridPlasmaPIC._open_hall_bath_add(heat.cumulative, last),
    )
    _mixed_pencil_heat_opening(proposed, reservoir_phase)
    _mixed_pencil_validate_heat_ledger(
        proposed.cumulative,
        thermal.bath_faces,
        proposed.elapsed,
        op,
        zero(proposed.elapsed);
        stage_split = false,
    )
    _mixed_pencil_validate_bath_energies(thermal.bath_faces, last, proposed.cumulative)
    return proposed
end

mutable struct _DistributedMixedHallPIC{O,M,W,L,C,R,S,K,X} <: HybridPlasmaPIC.AbstractModel
    const op::O
    const physics::M
    const work::W
    const layout::L
    const settings::C
    const reservoir::R
    const state::Base.RefValue{S}
    const shape::HybridPlasmaPIC.ShapeFunction
    # `nothing` keeps one projected RK4 field advance per step. Otherwise the
    # admitted step-doubling limits and grid-precision tolerances.
    const controller::K
    const ion_boundary::X
end

# Validate the optional field/pressure controller with the serial open Hall
# rules. Pressure tolerances apply only to evolved pressure.
function _mixed_pencil_controller(
    ::Type{T},
    max_levels,
    field_rtol,
    field_atol,
    pressure_rtol,
    pressure_atol,
    evolving::Bool,
) where {T}
    if max_levels === nothing
        all(isnothing, (field_rtol, field_atol, pressure_rtol, pressure_atol)) ||
            throw(ArgumentError("mixed Hall PIC controller tolerances require max_levels"))
        return nothing
    end
    levels = HybridPlasmaPIC._open_hall_limit("max_levels", max_levels)
    # Segment counts and level shifts must fit their concrete Int storage.
    levels < 8sizeof(Int) - 2 ||
        throw(ArgumentError("mixed Hall PIC max_levels exceeds checked segment-count range"))
    Base.checked_sub(Base.checked_mul(2, Int(1) << levels), 1)
    function tolerance(name, value, default)
        value === nothing && return default
        value isa Real || throw(ArgumentError("mixed Hall PIC $name must be real"))
        return value
    end
    rtol = tolerance("field_rtol", field_rtol, sqrt(eps(T)))
    atol = tolerance("field_atol", field_atol, zero(T))
    r = HybridPlasmaPIC._require_finite_nonnegative_real("field_rtol", rtol, T)
    a = HybridPlasmaPIC._require_finite_nonnegative_real("field_atol", atol, T)
    r < 1 && (r > 0 || a > 0) && (iszero(rtol) || r > 0) && (iszero(atol) || a > 0) || throw(
        ArgumentError(
            "mixed Hall PIC field tolerances must survive conversion and define a positive gate",
        ),
    )
    if evolving
        prtol = tolerance("pressure_rtol", pressure_rtol, sqrt(eps(T)))
        patol = tolerance("pressure_atol", pressure_atol, zero(T))
        pr = HybridPlasmaPIC._require_finite_nonnegative_real("pressure_rtol", prtol, T)
        pa = HybridPlasmaPIC._require_finite_nonnegative_real("pressure_atol", patol, T)
        (iszero(prtol) || pr > 0) && (iszero(patol) || pa > 0) ||
            throw(ArgumentError("mixed Hall PIC pressure tolerance disappears at grid precision"))
    else
        pressure_rtol === nothing && pressure_atol === nothing || throw(
            ArgumentError("mixed Hall PIC pressure tolerances require evolving electron pressure"),
        )
        pr = pa = zero(T)
    end
    return (
        max_levels = levels,
        field_rtol = r,
        field_atol = a,
        pressure_rtol = pr,
        pressure_atol = pa,
    )
end

function _mixed_pencil_pic_moments(op, species, layout, floor; shape = HybridPlasmaPIC.CIC())
    moments = _mixed_pencil_particle_moments(op, species, layout; shape)
    HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_PIC, "complete ion moments") do
        density = parent(moments.n)
        all(x -> x >= floor, density) ||
            throw(ArgumentError("mixed Hall PIC requires complete ion density at least nfloor"))
        momentum = map(parent, moments.momentum)
        HybridPlasmaPIC._normalize_ion_moments!(density, momentum, floor)
        all(a -> all(isfinite, a), momentum) ||
            throw(ArgumentError("mixed Hall PIC ion velocity is outside the finite stored range"))
    end
    return (n = moments.n, ui = moments.momentum)
end

function _mixed_pencil_pic_fields(B, moments, physics, op, work, pressure)
    hall =
        _mixed_pencil_hall_electric!(B, moments.n, moments.ui, physics, op, work.sat.hall; pressure)
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "completed Hall fields",
    ) do
        function detached(source)
            out = HybridPlasmaPIC.distributed_field(op)
            copyto!(parent(out), parent(source))
            return out
        end
        pe = pressure === nothing ? detached(hall.pe) : pressure
        return (
            B = B,
            E = map(detached, hall.E),
            J = map(detached, hall.J),
            pe = pe,
            n = moments.n,
            ui = moments.ui,
        )
    end
end

function _mixed_pencil_pic_totals(species, op)
    return _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PIC,
        "local ion inventory",
        "global ion inventory",
        HybridPlasmaPIC._OpenHallExchange(),
        HybridPlasmaPIC._open_hall_exchange_add,
    ) do
        HybridPlasmaPIC._open_hall_particle_totals(species)
    end
end

"""
    distributed_mixed_hall_pic(op, physics, species, B; shape=CIC(), pressure=nothing,
                               electron_inflow_pressure=nothing, sources=nothing,
                               ion_boundary=(:absorbing, :absorbing), max_ion_wall_contacts=4096,
                               ion_sheath_potential=nothing,
                               source_flux_profiles=nothing, max_levels=nothing,
                               field_rtol=nothing, field_atol=nothing,
                               pressure_rtol=nothing, pressure_atol=nothing, ...)

Initialize a rank-owned D2/D3 Hall PIC state. Use the same `CIC()`, `TSC()` or `PCS()`
shape on each rank. It folds at physical x endpoints and wraps transversely.
Ion seeds are detached and routed to their lower-cell owners. The initial
magnetic field is projected, and ion moments and Ohm fields are set from
the synchronized particles. Supply stored pressure and inflow pressures for
evolving electrons. A face can prescribe an affine outward heat flux or use
a relaxing or finite-capacity Robin bath through `electron_thermal_bath`.
Each x ion face can absorb, reflect specularly or absorb a fraction of the
marker weight using `ion_boundary`. The contact limit bounds partial paths.
A signed `ion_sheath_potential` supplies an optional thin material-minus-plasma
potential step per x face. Active sheath faces need zero inlet flux.
These faces have independent magnetic and thermal conditions.
The transverse dimensions are periodic. Supply explicit source records and a
reservoir seed to inject ions. Optional `source_flux_profiles` assigns
independent time-dependent flux multipliers to source faces.
An integer `max_levels` enables the serial open Hall dyadic step-doubling
controller for the field and evolved pressure advance. Each accepted level
`L` uses `2^L` paired RK4 segments and reports their exact composed work.
Unset tolerances then default to `field_rtol=sqrt(eps(T))`, `field_atol=0`
and, for evolving electrons only, `pressure_rtol=sqrt(eps(T))` and
`pressure_atol=0`. Leave `max_levels` and all four tolerances `nothing`
for one projected RK4 advance per step.
See `docs/DISTRIBUTED_MIXED_HALL_PIC.md`.
"""
function HybridPlasmaPIC.distributed_mixed_hall_pic(
    op::DistributedMixedShockOperators{D,T},
    physics,
    species,
    B;
    shape = HybridPlasmaPIC.CIC(),
    pressure = nothing,
    electron_inflow_pressure = nothing,
    targets = nothing,
    sat_speeds = nothing,
    electron_conductivity = nothing,
    electron_thermal_bath = nothing,
    electron_outward_heat_flux = nothing,
    electron_temperature_relaxation = nothing,
    sources = nothing,
    ion_boundary = (:absorbing, :absorbing),
    max_ion_wall_contacts = HybridPlasmaPIC._OPEN_HALL_DEFAULT_PARTIAL_CONTACT_LIMIT,
    ion_sheath_potential = nothing,
    source_flux_profiles = nothing,
    namespaces = nothing,
    reservoir_seed = nothing,
    max_births = nothing,
    max_particles = nothing,
    max_draws = nothing,
    rtol = 100eps(T),
    atol = zero(T),
    state_rtol = 100eps(T),
    state_atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    max_levels = nothing,
    field_rtol = nothing,
    field_atol = nothing,
    pressure_rtol = nothing,
    pressure_atol = nothing,
) where {D,T}
    requested_settings = (rtol, atol, work_rtol, work_atol, state_rtol, state_atol)
    config = _agree_configuration(op.comm, _MIXED_PENCIL_PIC) do
        physics isa HybridPlasmaPIC.HybridModel ||
            throw(ArgumentError("mixed Hall PIC requires a HybridModel"))
        _pencil_require_particle_shape(shape)
        closure = physics.closure
        if pressure === nothing
            closure isa HybridPlasmaPIC.IsothermalElectrons{T} &&
                electron_inflow_pressure === nothing || throw(
                ArgumentError(
                    "mixed Hall PIC without stored pressure requires grid-precision isothermal electrons",
                ),
            )
        else
            closure isa HybridPlasmaPIC.EvolvingElectrons{T} &&
                electron_inflow_pressure !== nothing || throw(
                ArgumentError(
                    "mixed Hall PIC with stored pressure requires evolving electrons and inflow pressure",
                ),
            )
        end
        all(HybridPlasmaPIC._particle_stored_zero, (physics.η, physics.ηH, physics.de2)) ||
            throw(ArgumentError("mixed Hall PIC requires original η=ηH=de2=0"))
        _require_mixed_components(B, 3, "initial mixed Hall PIC magnetic field")
        _mixed_pencil_preflight(op, (), pressure === nothing ? B : (B..., pressure))
        pressure === nothing ||
            all(>(zero(T)), parent(pressure)) ||
            throw(
                ArgumentError("initial mixed Hall PIC electron pressure must be strictly positive"),
            )
        floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
        controls = HybridPlasmaPIC._mixed_projection_controls(T, requested_settings...)
        controller = _mixed_pencil_controller(
            T,
            max_levels,
            field_rtol,
            field_atol,
            pressure_rtol,
            pressure_atol,
            pressure !== nothing,
        )
        walls = _mixed_pencil_ion_boundary(
            ion_boundary,
            T,
            max_ion_wall_contacts;
            sheath_potential = ion_sheath_potential,
        )
        floor, controls, closure, _pencil_shape_tag(shape), controller, walls
    end
    floor, controls, controller, walls = config[1], config[2], config[5], config[6]
    init_options = (
        rtol = HybridPlasmaPIC._from_exact(T, controls.rtol),
        atol = HybridPlasmaPIC._from_exact(T, controls.atol),
        work_rtol = HybridPlasmaPIC._from_exact(T, controls.work_rtol),
        work_atol = HybridPlasmaPIC._from_exact(T, controls.work_atol),
    )
    settings = (
        init_options.rtol,
        init_options.atol,
        init_options.work_rtol,
        init_options.work_atol,
        HybridPlasmaPIC._from_exact(T, controls.state_rtol),
        HybridPlasmaPIC._from_exact(T, controls.state_atol),
    )
    layout = _mixed_pencil_particle_layout(op)
    particles = _mixed_pencil_migrate_particles(op, species, layout)
    reservoir = _mixed_pencil_reservoir_configuration(
        op,
        particles;
        sources,
        source_flux_profiles,
        namespaces,
        reservoir_seed,
        max_births,
        max_particles,
        max_draws,
        ion_boundary = walls,
    )
    reservoir_phase = _mixed_pencil_reservoir_initial(reservoir, particles, op)
    face_targets, face_speeds = _agree_configuration(op.comm, _MIXED_PENCIL_PIC) do
        HybridPlasmaPIC._open_hall_face_penalty(
            T,
            targets,
            sat_speeds,
            [ps.q for ps in particles],
            reservoir === nothing ? nothing : reservoir.sources,
        )
    end
    work = HybridPlasmaPIC.distributed_mixed_hall_step_workspace(
        op;
        targets = face_targets,
        sat_speeds = face_speeds,
        electron_inflow_pressure,
        electron_conductivity,
        electron_thermal_bath,
        electron_outward_heat_flux,
        electron_temperature_relaxation,
        specular_faces = HybridPlasmaPIC._open_hall_specular_faces(walls),
    )
    moments = _mixed_pencil_pic_moments(op, particles, layout, floor; shape)
    B_owned, pe_owned = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "initial field storage",
    ) do
        owned = ntuple(_ -> HybridPlasmaPIC.distributed_field(op), 3)
        pe = if pressure === nothing
            nothing
        else
            out = HybridPlasmaPIC.distributed_field(op)
            copyto!(parent(out), parent(pressure))
            out
        end
        return owned, pe
    end
    HybridPlasmaPIC.project_mixed_field!(B_owned, B, op, work.projection; init_options...)
    fields = _mixed_pencil_pic_fields(B_owned, moments, physics, op, work, pe_owned)
    totals = _mixed_pencil_pic_totals(particles, op)
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "initial publication",
    ) do
        heat_phase =
            _mixed_pencil_heat_phase(work.thermal) ?
            (elapsed = zero(Rational{BigInt}), cumulative = HybridPlasmaPIC._OpenHallBathLedger()) :
            nothing
        snapshot = _MixedPencilPICState(
            zero(T),
            0,
            fields,
            particles,
            totals,
            reservoir_phase,
            nothing,
            heat_phase,
            _mixed_pencil_has_thermostat(work.thermal) ?
            HybridPlasmaPIC._OpenHallThermostatLedger() : nothing,
        )
        _DistributedMixedHallPIC(
            op,
            physics,
            work,
            layout,
            settings,
            reservoir,
            Ref(snapshot),
            shape,
            controller,
            walls,
        )
    end
end

function _mixed_pencil_pic_drift(
    species::Vector{P},
    gathered,
    h::T,
    op,
    walls,
) where {D,T,P<:HybridPlasmaPIC.ParticleSet{D,T}}
    exchange = HybridPlasmaPIC._OpenHallExchange
    add = HybridPlasmaPIC._open_hall_exchange_add
    exact = HybridPlasmaPIC._exact_rational
    duration = exact(h)
    zero_q = zero(duration)
    kick_energy = kick_work = zero_q
    kick_momentum = (zero_q, zero_q, zero_q)
    exited = [exchange() for _ = 1:(2*length(species))]
    ion_wall = _mixed_pencil_empty_ion_wall(walls, length(exited))
    retained = P[]
    for (s, ps) in enumerate(species)
        E, B = gathered.electric[s], gathered.magnetic[s]
        factor = HybridPlasmaPIC._validated_boris_factor(ps)
        half = HybridPlasmaPIC._boris_native_factor(factor) * h / T(2)
        indices = eachindex(ps.weight)
        scales = HybridPlasmaPIC._boris_batch_scales(ps.v, E, B, half, indices)
        native, _ = HybridPlasmaPIC._boris_batch_admission(ps, half, factor, h, scales...)
        guard = Val(!native)
        candidate = HybridPlasmaPIC.ParticleSet{D,T}(length(indices); q = ps.q, m = ps.m)
        kicks = HybridPlasmaPIC._OpenHallKickSums()
        keep = 0
        for p in indices
            initial = ntuple(c -> ps.v[c][p], 3)
            electric, magnetic = ntuple(c -> E[c][p], 3), ntuple(c -> B[c][p], 3)
            velocity =
                HybridPlasmaPIC._kick_eval(guard, initial..., electric..., magnetic..., factor, h)
            all(isfinite, velocity) || throw(
                ArgumentError("mixed Hall PIC Boris velocity is outside the finite stored range"),
            )
            HybridPlasmaPIC._open_hall_note_kick!(kicks, ps.weight[p], initial, velocity, electric)
            position = ntuple(d -> ps.x[d][p], Val(D))
            path = HybridPlasmaPIC._open_hall_advance_ion!(
                ion_wall,
                s,
                ps,
                position,
                velocity,
                ps.weight[p],
                h,
                duration,
                op.L,
                walls,
            )
            if path.face == 0
                keep += 1
                HybridPlasmaPIC._open_hall_put_particle!(
                    candidate,
                    keep,
                    path.position,
                    path.velocity,
                    path.weight,
                    ps.id[p],
                    ps.tag[p],
                )
            else
                side = 2 * (s - 1) + path.face
                event = HybridPlasmaPIC._open_hall_event(ps, path.weight, path.velocity)
                exited[side] = add(exited[side], event)
            end
        end
        energy, work, momentum = HybridPlasmaPIC._open_hall_kick_totals(kicks, ps, duration)
        kick_energy += energy
        kick_work += work
        kick_momentum = map(+, kick_momentum, momentum)
        push!(
            retained,
            keep == length(indices) ? candidate :
            HybridPlasmaPIC._prepare_particle_replacement(candidate, 1:keep),
        )
    end
    return retained, (; kick_energy, kick_work, kick_momentum, exited, ion_wall)
end

function _mixed_pencil_pic_receipt(local_transport, moved, previous, field, injection, op, walls)
    z = zero(Rational{BigInt})
    empty = HybridPlasmaPIC._OpenHallExchange()
    add_exchange = HybridPlasmaPIC._open_hall_exchange_add
    start = (
        totals = empty,
        kick_energy = z,
        kick_work = z,
        kick_momentum = (z, z, z),
        exited = fill(empty, length(local_transport.exited)),
        ion_wall = _mixed_pencil_empty_ion_wall(walls, length(local_transport.exited)),
    )
    function add(a, b)
        return (
            totals = add_exchange(a.totals, b.totals),
            kick_energy = a.kick_energy + b.kick_energy,
            kick_work = a.kick_work + b.kick_work,
            kick_momentum = map(+, a.kick_momentum, b.kick_momentum),
            exited = map(add_exchange, a.exited, b.exited),
            ion_wall = _mixed_pencil_ion_wall_add(a.ion_wall, b.ion_wall),
        )
    end
    global_transport = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PIC,
        "local ion work and boundary events",
        "global ion work and boundary events",
        start,
        add,
    ) do
        merge((totals = HybridPlasmaPIC._open_hall_particle_totals(moved),), local_transport)
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "completed ion ledger",
    ) do
        old, new = previous.totals, global_transport.totals
        exited, born = if injection === nothing
            global_transport.exited, empty
        else
            (
                map(add_exchange, global_transport.exited, injection.exited),
                foldl(add_exchange, injection.born; init = empty),
            )
        end
        wall =
            injection === nothing ? global_transport.ion_wall :
            _mixed_pencil_ion_wall_add(global_transport.ion_wall, injection.ion_wall)
        exits = foldl(add_exchange, exited; init = empty)
        loss = _mixed_pencil_wall_loss(exits, wall)
        accounted = add_exchange(new, loss)
        supply = add_exchange(old, born)
        scalars = _mixed_pencil_wall_needs_factors(walls) ? map(ps -> (ps.q, ps.m), moved) : nothing
        _mixed_pencil_validate_ion_wall(walls, wall, exited, op.L[1], supply.count, scalars)
        accounted.count == supply.count &&
            accounted.mass == supply.mass &&
            accounted.charge == supply.charge &&
            accounted.kinetic == supply.kinetic + global_transport.kick_energy &&
            accounted.momentum ==
            _mixed_pencil_ion_momentum(supply.momentum, global_transport.kick_momentum, wall) ||
            throw(
                ArgumentError("mixed Hall PIC ion inventory, work or exit balance does not close"),
            )
        report = (
            field = field,
            exits = exited,
            ion_before = old,
            ion_after = new,
            ion_energy_change = new.kinetic - old.kinetic,
            ion_energy_lost = loss.kinetic,
            kick_energy = global_transport.kick_energy,
            kick_work = global_transport.kick_work,
            kick_momentum = global_transport.kick_momentum,
            kick_defect = global_transport.kick_energy - global_transport.kick_work,
        )
        if injection !== nothing
            report = merge(
                report,
                (
                    born = injection.born,
                    ion_energy_injected = born.kinetic,
                    reservoir_draws = injection.draws,
                ),
            )
        end
        wall === nothing || (report = merge(report, (ion_wall = wall,)))
        return new, report
    end
end

function HybridPlasmaPIC.step!(sim::_DistributedMixedHallPIC, dt)
    op, physics, work, old = sim.op, sim.physics, sim.work, sim.state[]
    T = typeof(old.time)
    h, time, step, floor, shape, source_time, bath_energy, walls =
        _agree_configuration(op.comm, _MIXED_PENCIL_PIC) do
            dt isa Real || throw(ArgumentError("mixed Hall PIC timestep must be real"))
            isfinite(dt) && dt >= zero(dt) || throw(
                ArgumentError("mixed Hall PIC timestep must be originally finite and nonnegative"),
            )
            h = HybridPlasmaPIC._validated_nonnegative_dt(T, dt; name = "mixed Hall PIC")
            HybridPlasmaPIC._particle_stored_zero(dt) ||
                !HybridPlasmaPIC._particle_stored_zero(h) ||
                throw(ArgumentError("mixed Hall PIC nonzero timestep disappears in grid precision"))
            floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
            source_time = _mixed_pencil_heat_opening(old.heat_phase, old.reservoir_phase)
            faces = work.thermal === nothing ? nothing : work.thermal.bath_faces
            _mixed_pencil_heat_phase(work.thermal) == (old.heat_phase !== nothing) || throw(
                ArgumentError("mixed Hall accepted heat phase differs from its boundary laws"),
            )
            prior_field = old.report === nothing ? nothing : old.report.field
            _mixed_pencil_validate_thermostat_history(
                work.thermal,
                prior_field,
                old.thermostat_cumulative,
                old.step,
            )
            energy =
                old.heat_phase === nothing ? nothing :
                HybridPlasmaPIC._open_hall_finite_bath_energies(faces, old.heat_phase.cumulative)
            _mixed_pencil_admit_bath_energy(faces, energy)
            time, step = if iszero(h)
                old.time, old.step
            else
                HybridPlasmaPIC._require_resolved_dt("mixed Hall PIC", h)
                HybridPlasmaPIC._validated_step_clock(old.time, old.step, h)
            end
            # Agree before any rank enters reservoir planning, the heat bound or a retry loop.
            return (
                h,
                time,
                step,
                floor,
                sim.shape,
                source_time,
                energy,
                sim.ion_boundary,
                sim.controller,
                work.thermal !== nothing,
                sim.reservoir !== nothing,
            )
        end
    iszero(h) && return sim
    reservoir = sim.reservoir
    plan =
        reservoir === nothing ? nothing :
        _mixed_pencil_reservoir_plan(reservoir, old.reservoir_phase, h, old.totals.count, op)
    controller = sim.controller
    B, pe, scratch = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "field candidate allocation",
    ) do
        scalar_field() = HybridPlasmaPIC.distributed_field(op)
        vector_field() = ntuple(_ -> scalar_field(), 3)
        evolving = work.thermal !== nothing
        trials =
            controller === nothing ? nothing :
            (
                coarse = vector_field(),
                half = vector_field(),
                fine = vector_field(),
                pressure = evolving ?
                           (coarse = scalar_field(), half = scalar_field(), fine = scalar_field()) : nothing,
            )
        return vector_field(), evolving ? scalar_field() : nothing, trials
    end
    f = old.fields
    field = if controller === nothing
        pressure = pe === nothing ? nothing : (out = pe, input = f.pe)
        _mixed_pencil_single_advance!(
            B,
            f.B,
            f.n,
            f.ui,
            physics,
            op,
            work,
            h,
            sim.settings,
            pressure,
            source_time,
            bath_energy,
        )
    else
        _mixed_pencil_controlled_advance!(
            B,
            pe,
            f,
            physics,
            op,
            work,
            h,
            sim.settings,
            source_time,
            controller,
            scratch,
            bath_energy,
        )
    end
    force = _mixed_pencil_hall_electric!(B, f.n, f.ui, physics, op, work.sat.hall; pressure = pe)
    gathered = _mixed_pencil_gather_particles(op, old.species, sim.layout, force.E, B; shape)
    retained, transport = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PIC,
        "Boris kick and ion boundary drift",
    ) do
        _mixed_pencil_pic_drift(old.species, gathered, h, op, walls)
    end
    injection =
        plan === nothing ? nothing :
        _mixed_pencil_reservoir_inject(reservoir, plan, retained, h, op, walls)
    candidate = injection === nothing ? retained : injection.particles
    moved = _mixed_pencil_migrate_particles(op, candidate, sim.layout)
    moments = _mixed_pencil_pic_moments(op, moved, sim.layout, floor; shape)
    fields = _mixed_pencil_pic_fields(B, moments, physics, op, work, pe)
    totals, report = _mixed_pencil_pic_receipt(transport, moved, old, field, injection, op, walls)
    reservoir_phase = plan === nothing ? nothing : plan.phase
    next = HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_PIC, "step publication") do
        heat_phase =
            _mixed_pencil_next_heat(old.heat_phase, field, reservoir_phase, work.thermal, op)
        thermostat_cumulative =
            old.thermostat_cumulative === nothing ? nothing :
            HybridPlasmaPIC._open_hall_thermostat_add(
                old.thermostat_cumulative,
                field.thermal.thermostat,
            )
        _mixed_pencil_validate_thermostat_history(work.thermal, field, thermostat_cumulative, step)
        _MixedPencilPICState(
            time,
            step,
            fields,
            moved,
            totals,
            reservoir_phase,
            report,
            heat_phase,
            thermostat_cumulative,
        )
    end
    sim.state[] = next
    return sim
end

"""
    mixed_hall_pic_state(sim)

Return the completed rank-owned fields, particle populations, clock and last
global work and exit receipt. Treat all returned arrays as read-only. This
local accessor performs no communication or copies.
"""
HybridPlasmaPIC.mixed_hall_pic_state(sim::_DistributedMixedHallPIC) = sim.state[]
