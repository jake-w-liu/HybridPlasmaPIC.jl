const _QuasineutralDragReceipt = @NamedTuple{
    electron_work::_QuasineutralQ,
    ion_work::_QuasineutralQ,
    ion_impulse::NTuple{3,_QuasineutralQ},
}

const _QuasineutralDragMarkers{T} = @NamedTuple{x::Vector{T}, v::NTuple{3,Vector{T}}}

struct _QuasineutralDragOpening{T}
    phase_space::Vector{_QuasineutralDragMarkers{T}}
    magnetic::NTuple{2,Vector{T}}
    internal_energy::Vector{T}
end

struct _QuasineutralDragHistory{T}
    last::_QuasineutralDragReceipt
    cumulative::_QuasineutralDragReceipt
    opening::Union{Nothing,_QuasineutralDragOpening{T}}
end

struct _QuasineutralInertialPhase{T}
    particles::Vector{_ElectrostaticHostParticle{1,T}}
    magnetic::NTuple{2,Vector{T}}
    internal_energy::Union{Nothing,Vector{T}}
    electric::NTuple{3,Vector{T}}
    density::Vector{T}
    electron_velocity::NTuple{3,Vector{T}}
    time::T
    step::Int
    last_dt::T
    initial_energy::_QuasineutralEnergy
    energy::_QuasineutralEnergy
    last_energy_change::_QuasineutralEnergy
    last_joule_heating::_QuasineutralQ
    cumulative_joule_heating::_QuasineutralQ
    conduction::Union{Nothing,_QuasineutralConduction}
    tensor_drag::Union{Nothing,_QuasineutralDragHistory{T}}
    heat_opening::Union{Nothing,_QuasineutralDragOpening{T}}
end

"""
    QuasineutralInertialHybrid(grid, species; electron_mass, shape=CIC(), guide_field=0,
                              nfloor=0, adiabatic_index=nothing,
                              collision_rates=nothing, electron_conductivity=0,
                              electron_heat_flux_limit=nothing,
                              magnetic=nothing, internal_energy=nothing)

Periodic 1D3V hybrid PIC with full electron inertia in the quasineutral,
no-displacement-current model. The grid is a periodic CPU Float32/Float64
`YeeGrid{1}`. Choose `CIC()`, `TSC()` or `PCS()` for ion coupling. The model owns
ion populations, two transverse magnetic
edge arrays and optional nodal adiabatic internal energy. The electric field
is an algebraic, three-component nodal solve with reciprocal ion response.
The constructor initializes the synchronized state.

Each `collision_rates` entry is a nonnegative scalar or a
`(parallel=..., perpendicular=...)` pair of nonnegative electron-ion
momentum-transfer rates for one ion population. The default is all zero.
Anisotropic drag uses the stage magnetic direction where the population
has nonzero relative flow. Active drag pairs the electron force with matching ion
recoil and deposits the dissipated energy into the `adiabatic_index` thermal
reservoir. For Fourier heat set `electron_conductivity` to a scalar or
`(parallel=..., perpendicular=..., magnetic_scale=...)` with an optional
`reference_temperature` for capped Spitzer scaling. The projection uses
the stage magnetic field on the heat face. A positive
`electron_heat_flux_limit=α` applies a harmonic hot-donor cap.
"""
struct QuasineutralInertialHybrid{T,K,S<:Union{CIC,TSC,PCS}}
    g::YeeGrid{1,T}
    shape::S
    electron_mass::T
    guide_field::T
    nfloor::T
    adiabatic_index::Union{Nothing,T}
    collision_rates::Tuple
    electron_conductivity::K
    electron_heat_flux_limit::Union{Nothing,T}
    _species_binding::Tuple
    _phase::Base.RefValue{Union{Nothing,_QuasineutralInertialPhase{T}}}
    _busy::Threads.Atomic{Bool}
end

function QuasineutralInertialHybrid(
    g::YeeGrid{1,T},
    species::AbstractVector;
    electron_mass::Real,
    shape::Union{CIC,TSC,PCS} = CIC(),
    guide_field::Real = 0,
    nfloor::Real = 0,
    adiabatic_index::Union{Nothing,Real} = nothing,
    collision_rates::Union{Nothing,Tuple,AbstractVector} = nothing,
    electron_conductivity::Union{Real,NamedTuple} = 0,
    electron_heat_flux_limit::Union{Nothing,Real} = nothing,
    magnetic = nothing,
    internal_energy = nothing,
) where {T}
    T <: Union{Float32,Float64} && g.periodic == (true,) || throw(
        ArgumentError("quasineutral inertia requires a periodic CPU Float32/Float64 Yee grid"),
    )
    Base.require_one_based_indexing(species)
    isempty(species) &&
        throw(ArgumentError("quasineutral inertia needs at least one ion population"))
    _cold_arithmetic(T)
    _validate_yee_fluid_ions(species, g)
    mass = _require_finite_positive_real("electron mass", electron_mass, T)
    Bx = _require_finite_real("guide field", guide_field, T)
    isfinite(nfloor) && _stored_nonnegative(nfloor) ||
        throw(ArgumentError("quasineutral density floor must be finite and nonnegative"))
    floor = _require_finite_nonnegative_real("quasineutral density floor", nfloor, T)
    _particle_stored_zero(floor) &&
        !_particle_stored_zero(nfloor) &&
        throw(ArgumentError("nonzero quasineutral density floor must be representable"))
    gamma = if adiabatic_index === nothing
        nothing
    else
        value = _require_finite_real("adiabatic index", adiabatic_index, T)
        adiabatic_index > 1 && value > one(T) || throw(
            ArgumentError("quasineutral adiabatic index must be representably greater than one"),
        )
        value
    end
    rates = _qni_collision_rates(collision_rates, length(species), T)
    gamma === nothing &&
        any(_qni_collision_active, rates) &&
        throw(ArgumentError("electron-ion friction requires adiabatic electrons for Joule heat"))
    conductivity = _qni_conductivity(electron_conductivity, T)
    active = !_yee_conductivity_inactive(conductivity)
    gamma === nothing &&
        active &&
        throw(ArgumentError("quasineutral conduction requires adiabatic electrons"))
    saturation = if electron_heat_flux_limit === nothing
        nothing
    else
        active || throw(ArgumentError("quasineutral heat flux limiting needs active conductivity"))
        isfinite(electron_heat_flux_limit) && _stored_positive(electron_heat_flux_limit) ||
            throw(ArgumentError("electron_heat_flux_limit must be finite and positive"))
        _require_finite_positive_real("electron_heat_flux_limit", electron_heat_flux_limit, T)
    end
    model = QuasineutralInertialHybrid(
        g,
        shape,
        mass,
        Bx,
        floor,
        gamma,
        rates,
        conductivity,
        saturation,
        _yee_fluid_ion_binding(species),
        Ref{Union{Nothing,_QuasineutralInertialPhase{T}}}(nothing),
        Threads.Atomic{Bool}(false),
    )
    return init!(model, species; magnetic, internal_energy)
end

function _qni_conductivity(spec, ::Type{T}) where {T}
    value = _yee_electron_conductivity(spec, T)
    if value isa NamedTuple && value.parallel == value.perpendicular
        spec.parallel == spec.perpendicular ||
            throw(ArgumentError("quasineutral heat anisotropy must be representable"))
        # Temperature dependence survives the isotropic limit.
        value.reference_temperature === nothing && (value = value.parallel)
    end
    return _yee_conductivity_inactive(value) ? zero(T) : value
end

function _qni_collision_coefficient(rate, ::Type{T}) where {T}
    rate isa Real || throw(ArgumentError("quasineutral collision rates must be real"))
    isfinite(rate) && _stored_nonnegative(rate) ||
        throw(ArgumentError("quasineutral collision rates must be finite and nonnegative"))
    stored = _require_finite_nonnegative_real("quasineutral collision rate", rate, T)
    _particle_stored_zero(stored) &&
        !_particle_stored_zero(rate) &&
        throw(ArgumentError("nonzero quasineutral collision rate must be representable"))
    # A signed zero is stored as +0 so equal laws compare equal on restore.
    return _particle_stored_zero(stored) ? zero(T) : stored
end

function _qni_collision_rates(rates, count, ::Type{T}) where {T}
    rates === nothing && return ntuple(_ -> zero(T), count)
    length(rates) == count ||
        throw(DimensionMismatch("quasineutral friction needs one rate per ion population"))
    return Tuple(
        map(collect(rates)) do rate
            rate isa NamedTuple || return _qni_collision_coefficient(rate, T)
            length(rate) == 2 && haskey(rate, :parallel) && haskey(rate, :perpendicular) || throw(
                ArgumentError("quasineutral tensor rates require parallel and perpendicular"),
            )
            parallel = _qni_collision_coefficient(rate.parallel, T)
            perpendicular = _qni_collision_coefficient(rate.perpendicular, T)
            if parallel == perpendicular
                rate.parallel == rate.perpendicular ||
                    throw(ArgumentError("quasineutral collision anisotropy must be representable"))
                return parallel
            end
            (; parallel, perpendicular)
        end,
    )
end

_qni_collision_active(rate::Real) = !iszero(rate)
_qni_collision_active(::NamedTuple) = true
_qni_frictional(model::QuasineutralInertialHybrid) =
    any(_qni_collision_active, model.collision_rates)
_qni_tensor_drag(model::QuasineutralInertialHybrid) =
    any(r -> r isa NamedTuple, model.collision_rates)
_qni_conducting(model::QuasineutralInertialHybrid) =
    !_yee_conductivity_inactive(model.electron_conductivity)
_qni_variable_heat(model) =
    model.electron_conductivity isa NamedTuple || model.electron_heat_flux_limit !== nothing
_qni_heat_witness(model) = _qni_variable_heat(model) && !_qni_tensor_drag(model)

_qni_zero_energy() = _QuasineutralEnergy(ntuple(_ -> zero(_QuasineutralQ), Val(4)))

function _qni_zero_drag_receipt()
    z = zero(_QuasineutralQ)
    return _QuasineutralDragReceipt((z, z, (z, z, z)))
end

function _qni_add_drag_receipt(a, b)
    return _QuasineutralDragReceipt((
        a.electron_work + b.electron_work,
        a.ion_work + b.ion_work,
        map(+, a.ion_impulse, b.ion_impulse),
    ))
end

function _qni_drag_history(model::QuasineutralInertialHybrid{T}, previous, receipt) where {T}
    _qni_tensor_drag(model) || return nothing
    if previous === nothing
        zero_receipt = _qni_zero_drag_receipt()
        return _QuasineutralDragHistory{T}(zero_receipt, zero_receipt, nothing)
    end
    opening = _qni_opening(previous)
    cumulative = _qni_add_drag_receipt(previous.tensor_drag.cumulative, receipt)
    return _QuasineutralDragHistory{T}(receipt, cumulative, opening)
end

# Drag and state-dependent heat share one latest private opening. Advances
# allocate fresh moving leaves and retain the immutable marker inventory.
function _qni_opening(previous::_QuasineutralInertialPhase{T}) where {T}
    phase_space = map(ps -> (x = only(ps.x), v = ps.v), previous.particles)
    return _QuasineutralDragOpening{T}(phase_space, previous.magnetic, previous.internal_energy)
end

function _qni_validate_physical(
    model::QuasineutralInertialHybrid{T},
    species,
    magnetic,
    internal,
) where {T}
    _validate_yee_fluid_ions(species, model.g)
    isequal(_yee_fluid_ion_binding(species), model._species_binding) ||
        throw(ArgumentError("quasineutral ion population counts, charges and masses differ"))
    count = only(model.g.n)
    magnetic isa NTuple{2,Vector{T}} &&
        all(a -> length(a) == count && all(isfinite, a), magnetic) || throw(
        ArgumentError("quasineutral magnetic storage needs two finite grid-precision edge vectors"),
    )
    if model.adiabatic_index === nothing
        internal === nothing ||
            throw(ArgumentError("electron internal energy requires an adiabatic index"))
    else
        internal isa Vector{T} &&
            length(internal) == count &&
            all(e -> isfinite(e) && _stored_positive(e), internal) ||
            throw(ArgumentError("quasineutral internal energy must be positive at every node"))
    end
    arrays = internal === nothing ? magnetic : (magnetic..., internal)
    particle_arrays = Tuple(a for ps in species for a in _yee_fluid_ion_arrays(ps))
    _yee_check_independent_arrays((arrays..., particle_arrays...))
    return nothing
end

function _qni_energy(model, species, magnetic, internal, fields)
    Q = _exact_rational
    dx = fields.dx
    ion = _kinetic_energy_rational(species)
    electron_bulk = zero(_QuasineutralQ)
    magnetic_energy = length(fields.density) * Q(model.guide_field)^2
    for i in eachindex(fields.density)
        speed2 = sum(c -> abs2(fields.electron_velocity[c][i]), 1:3)
        electron_bulk += fields.density[i] * speed2
        magnetic_energy += Q(magnetic[1][i])^2 + Q(magnetic[2][i])^2
    end
    thermal = internal === nothing ? zero(_QuasineutralQ) : dx * sum(Q, internal)
    return (
        ion = ion,
        electron_bulk = dx * Q(model.electron_mass) * electron_bulk / 2,
        magnetic = dx * magnetic_energy / 2,
        internal = thermal,
    )
end

function _qni_phase(
    model::QuasineutralInertialHybrid{T},
    species,
    magnetic,
    internal,
    clock,
    dt,
    previous;
    joule::_QuasineutralQ = zero(_QuasineutralQ),
    heat = nothing,
    drag_receipt = nothing,
) where {T}
    _qni_validate_physical(model, species, magnetic, internal)
    fields = _qni_stage(model, species, magnetic, internal; rates = false)
    density = map(n -> _cold_represent(T, n, "quasineutral ion density"), fields.density)
    all(_stored_positive, density) ||
        throw(ArgumentError("quasineutral density must remain positive in storage"))
    electric = map(fields.electric) do a
        map(x -> _cold_represent(T, x, "quasineutral electric field"), a)
    end
    electron = map(fields.electron_velocity) do a
        map(x -> _cold_represent(T, x, "quasineutral electron velocity"), a)
    end
    energy = _qni_energy(model, species, magnetic, internal, fields)
    initial = previous === nothing ? energy : previous.initial_energy
    change =
        previous === nothing ? _qni_zero_energy() :
        _QuasineutralEnergy(map(-, Tuple(energy), Tuple(previous.energy)))
    cumulative_joule = previous === nothing ? joule : previous.cumulative_joule_heating + joule
    conduction = if !_qni_conducting(model)
        nothing
    elseif previous === nothing
        z = zero(_QuasineutralQ)
        _QuasineutralConduction((fill(z, length(density)), z, z, z, z))
    else
        net_heat = sum(heat.nodal_heat)
        iszero(net_heat) || error("exact quasineutral RK4 heat transfer is unbalanced")
        ideal_change = net_heat + heat.other_internal_work
        (
            last_nodal_heat = heat.nodal_heat,
            last_entropy_production = heat.entropy,
            cumulative_entropy_production = previous.conduction.cumulative_entropy_production +
                                            heat.entropy,
            last_other_internal_work = heat.other_internal_work,
            last_internal_rounding = change.internal - ideal_change,
        )
    end
    return _QuasineutralInertialPhase(
        species,
        magnetic,
        internal,
        electric,
        density,
        electron,
        clock[1],
        clock[2],
        dt,
        initial,
        energy,
        change,
        joule,
        cumulative_joule,
        conduction,
        _qni_drag_history(model, previous, drag_receipt),
        _qni_heat_witness(model) && previous !== nothing ? _qni_opening(previous) : nothing,
    )
end

function _qni_state(model)
    phase = model._phase[]
    phase === nothing && throw(ArgumentError("quasineutral model requires initialization"))
    return phase
end

"""
    init!(model::QuasineutralInertialHybrid, species; magnetic=nothing, internal_energy=nothing)

Replace the complete synchronized trajectory, retaining the configured
population order, counts, charges and masses. The default transverse field is
zero. An adiabatic model requires positive nodal internal energy.
"""
function init!(
    model::QuasineutralInertialHybrid{T},
    species::AbstractVector;
    magnetic = nothing,
    internal_energy = nothing,
) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        Base.require_one_based_indexing(species)
        field = magnetic === nothing ? ntuple(_ -> zeros(T, only(model.g.n)), Val(2)) : magnetic
        _qni_validate_physical(model, species, field, internal_energy)
        phase = _qni_phase(
            model,
            _yee_fluid_ion_copy(species, T),
            map(copy, field),
            internal_energy === nothing ? nothing : copy(internal_energy),
            (zero(T), 0),
            zero(T),
            nothing,
        )
        model._phase[] = phase
        return model
    finally
        _cold_release(model)
    end
end

# A weighted sum of the rates of each stage times the step.
@inline function _qni_increment(rate::F, number::N, h, stages, coefficients) where {F,N}
    terms = map(stages, coefficients) do stage, a
        map(x -> number(a) * x, rate(stage))
    end
    return map(x -> number(h) * x, reduce((a, b) -> map(+, a, b), terms))
end

# The remainder of a periodic coordinate.
_qni_wrap(::_ExactNumber, x, L) = mod(x, L)
@inline function _qni_wrap(::_BoundedNumber, x, L)
    turns = floor(x.value[1] / L.value[1])
    inside = iszero(turns) ? x : x - _bounded(turns) * L
    head = inside.value[1]
    # The bounds leave room for the second parts and for the rounding of the comparisons.
    room = inside.error + L.error + 0x1p-50 * L.value[1]
    return room < head && head + room < L.value[1] ? inside : _BOUNDED_UNDECIDED
end

function _qni_advance_markers!(ps::ParticleSet{1,T}, rates, step, coefficients, period::T) where {T}
    nearest = _boris_accuracy_mode()
    for p in eachindex(ps.weight)
        x, v = ps.x[1][p], map(a -> a[p], ps.v)
        wrapped, velocity... = _round_each_once(T, nearest) do number
            rate(ion) = _qni_marker_rates(number, ion, p)
            travel, kick... = _qni_increment(rate, number, step, rates, coefficients)
            endpoint = _qni_wrap(number, number(x) + travel, number(period))
            return endpoint, map((a, b) -> number(a) + b, v, kick)...
        end
        # A remainder just below the period can round up to it.
        ps.x[1][p] = wrapped == period ? zero(T) : wrapped
        all(isfinite, velocity) ||
            throw(ArgumentError("quasineutral ion velocity exceeds the storage range"))
        foreach((a, value) -> a[p] = value, ps.v, velocity)
    end
    return nothing
end

function _qni_advance(model::QuasineutralInertialHybrid{T}, old, h, stages, coefficients) where {T}
    step, nearest = _PreparedRational(h), _boris_accuracy_mode()
    # The stage only writes phase-space leaves. The owned fixed weights and
    # provenance can be read by every stage without copying them.
    species = map(old.particles) do ps
        ParticleSet{1,T}(map(copy, ps.x), map(copy, ps.v), ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    for (s, ps) in enumerate(species)
        rates = map(stage -> stage.ion[s], stages)
        _qni_advance_markers!(ps, rates, step, coefficients, only(model.g.L))
    end
    function advance_field(values, derivative, name)
        rates = map(derivative, stages)
        result = map(eachindex(values)) do i
            _round_once(T, nearest) do number
                rate(field) = (number(field[i]),)
                number(values[i]) + only(_qni_increment(rate, number, step, rates, coefficients))
            end
        end
        all(isfinite, result) ||
            throw(ArgumentError("quasineutral $name exceeds the storage range"))
        return result
    end
    magnetic = ntuple(Val(2)) do c
        advance_field(old.magnetic[c], stage -> stage.magnetic[c], "magnetic field")
    end
    internal = if old.internal_energy === nothing
        nothing
    else
        result = advance_field(old.internal_energy, stage -> stage.internal, "internal energy")
        all(_stored_positive, result) ||
            throw(ArgumentError("quasineutral internal energy left its positive domain"))
        result
    end
    return species, magnetic, internal
end

function _qni_conductive_quadrature(stages, weights, interval)
    heat = map(stage -> stage.conduction, stages)
    function integrate(values)
        return interval * sum(k -> weights[k] * values[k], eachindex(weights))
    end
    nodal_heat = map((node...) -> integrate(node), map(stage -> stage.nodal_heat_rate, heat)...)
    return (
        nodal_heat = nodal_heat,
        entropy = integrate(map(stage -> stage.entropy_rate, heat)),
        other_internal_work = integrate(map(stage -> stage.other_internal_rate, heat)),
    )
end

function _qni_drag_quadrature(stages, weights, interval)
    integrate(values) = interval * sum(k -> weights[k] * values[k], eachindex(weights))
    work = map(stage -> stage.friction_work, stages)
    electron_work = integrate(map(rate -> rate.electron_work, work))
    ion_work = integrate(map(rate -> rate.ion_work, work))
    ion_impulse = ntuple(c -> integrate(map(stage -> stage.drag_ion_force[c], stages)), Val(3))
    return _QuasineutralDragReceipt((electron_work, ion_work, ion_impulse))
end

function _qni_step_candidate(model, old, h; opening_stage = nothing)
    stage(species, magnetic, internal) =
        _qni_stage(model, species, magnetic, internal; rates = true, heat_dt = h)
    a =
        opening_stage === nothing ? stage(old.particles, old.magnetic, old.internal_energy) :
        opening_stage
    b = stage(_qni_advance(model, old, h / 2, (a,), (1.0,))...)
    c = stage(_qni_advance(model, old, h / 2, (b,), (1.0,))...)
    d = stage(_qni_advance(model, old, h, (c,), (1.0,))...)
    stages, weights, interval = (a, b, c, d), (1, 2, 2, 1), h / 6
    updated = _qni_advance(model, old, interval, stages, map(Float64, weights))
    joule = interval * (a.joule + 2 * b.joule + 2 * c.joule + d.joule)
    heat = _qni_conducting(model) ? _qni_conductive_quadrature(stages, weights, interval) : nothing
    drag_receipt = if _qni_tensor_drag(model)
        receipt = _qni_drag_quadrature(stages, weights, interval)
        iszero(receipt.electron_work + receipt.ion_work + joule) ||
            error("exact quasineutral tensor drag does not close RK work")
        receipt
    else
        nothing
    end
    return (; updated, joule, heat, drag_receipt)
end

"""
    step!(model::QuasineutralInertialHybrid, dt)

Advance synchronized particles, transverse magnetic field, and optional
electron internal energy using classical RK4. Each stage constructs its own
instantaneous CIC current, electron flow, friction, heat flux, and original-row
electric solve. The work receipts use the same RK4 quadrature as the update.
A rejected stage leaves the physical state and clock intact.
"""
function step!(model::QuasineutralInertialHybrid{T}, dt::Real) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        old = _qni_state(model)
        tau = _require_finite_positive_real("quasineutral timestep", dt, T)
        clock = _validated_step_clock(old.time, old.step, tau)
        h = _exact_rational(tau)
        trial = _qni_step_candidate(model, old, h)
        model._phase[] = _qni_phase(
            model,
            trial.updated...,
            clock,
            tau,
            old;
            joule = trial.joule,
            heat = trial.heat,
            drag_receipt = trial.drag_receipt,
        )
        return model
    finally
        _cold_release(model)
    end
end

"""
    quasineutral_inertial_state(model::QuasineutralInertialHybrid)

Return detached synchronized quasineutral fields, ion populations, collision
rates, and work history, including the exact last-step and cumulative Joule
heating receipts. Tensor drag adds signed work and ion impulse receipts.
Conducting models also expose their conductivity and heat history.
"""
function quasineutral_inertial_state(model::QuasineutralInertialHybrid)
    _cold_acquire(model)
    try
        s = _qni_state(model)
        cumulative = _QuasineutralEnergy(map(-, Tuple(s.energy), Tuple(s.initial_energy)))
        result = (
            particles = s.particles,
            electric = s.electric,
            magnetic = s.magnetic,
            guide_field = model.guide_field,
            density = s.density,
            electron_velocity = s.electron_velocity,
            internal_energy = s.internal_energy,
            time = s.time,
            step = s.step,
            last_dt = s.last_dt,
            energy = s.energy,
            last_energy_change = s.last_energy_change,
            cumulative_energy_change = cumulative,
            collision_rates = model.collision_rates,
            last_joule_heating = s.last_joule_heating,
            cumulative_joule_heating = s.cumulative_joule_heating,
        )
        if s.tensor_drag !== nothing
            history = s.tensor_drag
            drag_work = (last = history.last, cumulative = history.cumulative)
            result = merge(result, (tensor_drag = drag_work,))
        end
        if s.conduction !== nothing
            result = merge(
                result,
                (electron_conductivity = model.electron_conductivity, conduction = s.conduction),
            )
            if model.electron_heat_flux_limit !== nothing
                result = merge(result, (electron_heat_flux_limit = model.electron_heat_flux_limit,))
            end
        end
        return deepcopy(result)
    finally
        _cold_release(model)
    end
end

"""
    quasineutral_inertial_diagnostics(model::QuasineutralInertialHybrid)

Evaluate the original field rows and signed semidiscrete energy rates at the
owned endpoint. `friction` reports the exact electron friction work, ion
recoil work and Joule heating rate, whose sum is checked to be zero.
Tensor drag exposes the exact population nodal drag vectors and ion force.
Conducting models report the exact nodal conductive power and entropy rate.
"""
function quasineutral_inertial_diagnostics(model::QuasineutralInertialHybrid{T}) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        state = _qni_state(model)
        stage = _qni_stage(
            model,
            state.particles,
            state.magnetic,
            state.internal_energy;
            rates = true,
            balance = true,
        )
        result = (
            energy = deepcopy(state.energy),
            energy_rate = stage.energy_rate,
            friction = stage.friction_work,
            last_total_change = sum(state.last_energy_change),
            cumulative_total_change = sum(state.energy) - sum(state.initial_energy),
        )
        if stage.drag_ion_force !== nothing
            drag = (ion_force = stage.drag_ion_force, nodal_drag = stage.friction.drag)
            result = merge(result, (tensor_drag = drag,))
        end
        stage.conduction === nothing && return result
        heat = stage.conduction
        conduction = (nodal_heat_rate = heat.nodal_heat_rate, entropy_rate = heat.entropy_rate)
        if heat.faces !== nothing
            conduction = merge(conduction, heat.faces)
        end
        return merge(result, (; conduction))
    finally
        _cold_release(model)
    end
end
