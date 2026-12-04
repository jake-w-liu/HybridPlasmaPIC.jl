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
end

"""
    QuasineutralInertialHybrid(grid, species; electron_mass, guide_field=0,
                              nfloor=0, adiabatic_index=nothing,
                              collision_rates=nothing,
                              magnetic=nothing, internal_energy=nothing)

Periodic 1D3V hybrid PIC with full electron inertia in the quasineutral,
no-displacement-current model. The grid is a periodic CPU Float32/Float64
`YeeGrid{1}`. The model owns CIC ion populations, two transverse magnetic
edge arrays and optional nodal adiabatic internal energy. The electric field
is an algebraic, three-component nodal solve with reciprocal ion response.
The constructor initializes the synchronized state.

`collision_rates` gives one constant, finite, nonnegative electron-ion
momentum-transfer rate per ion population (default all zero). A positive
rate adds electron friction against that population's CIC mean velocity, the
equal and opposite ion recoil, and Joule heating of the electron internal
energy, so it requires `adiabatic_index`.
"""
struct QuasineutralInertialHybrid{T}
    g::YeeGrid{1,T}
    electron_mass::T
    guide_field::T
    nfloor::T
    adiabatic_index::Union{Nothing,T}
    collision_rates::Tuple
    _species_binding::Tuple
    _phase::Base.RefValue{Union{Nothing,_QuasineutralInertialPhase{T}}}
    _busy::Threads.Atomic{Bool}
end

function QuasineutralInertialHybrid(
    g::YeeGrid{1,T},
    species::AbstractVector;
    electron_mass::Real,
    guide_field::Real = 0,
    nfloor::Real = 0,
    adiabatic_index::Union{Nothing,Real} = nothing,
    collision_rates::Union{Nothing,Tuple,AbstractVector} = nothing,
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
        any(r -> !iszero(r), rates) &&
        throw(ArgumentError("electron-ion friction requires adiabatic electrons for Joule heat"))
    model = QuasineutralInertialHybrid(
        g,
        mass,
        Bx,
        floor,
        gamma,
        rates,
        _yee_fluid_ion_binding(species),
        Ref{Union{Nothing,_QuasineutralInertialPhase{T}}}(nothing),
        Threads.Atomic{Bool}(false),
    )
    return init!(model, species; magnetic, internal_energy)
end

function _qni_collision_rates(rates, count, ::Type{T}) where {T}
    rates === nothing && return ntuple(_ -> zero(T), count)
    length(rates) == count ||
        throw(DimensionMismatch("quasineutral friction needs one rate per ion population"))
    return Tuple(
        map(collect(rates)) do rate
            rate isa Real || throw(ArgumentError("quasineutral collision rates must be real"))
            isfinite(rate) && _stored_nonnegative(rate) ||
                throw(ArgumentError("quasineutral collision rates must be finite and nonnegative"))
            stored = _require_finite_nonnegative_real("quasineutral collision rate", rate, T)
            _particle_stored_zero(stored) &&
                !_particle_stored_zero(rate) &&
                throw(ArgumentError("nonzero quasineutral collision rate must be representable"))
            # A signed zero is stored as +0 so equal laws compare equal on restore.
            _particle_stored_zero(stored) ? zero(T) : stored
        end,
    )
end

_qni_frictional(model::QuasineutralInertialHybrid) = any(r -> !iszero(r), model.collision_rates)

_qni_zero_energy() = _QuasineutralEnergy(ntuple(_ -> zero(_QuasineutralQ), Val(4)))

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

function _qni_advance(model::QuasineutralInertialHybrid{T}, old, h, stages, coefficients) where {T}
    Q = _exact_rational
    # The stage only writes phase-space leaves. The owned fixed weights and
    # provenance can be read by every stage without copying them.
    species = map(old.particles) do ps
        ParticleSet{1,T}(map(copy, ps.x), map(copy, ps.v), ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    for (s, ps) in enumerate(species)
        for p in eachindex(ps.weight)
            drift = sum(k -> coefficients[k] * stages[k].ion[s].position[p], eachindex(stages))
            endpoint = Q(ps.x[1][p]) + h * drift
            ps.x[1][p] = _periodic_represented_lift(endpoint, only(model.g.L)).wrapped
            for c = 1:3
                acceleration = sum(
                    k -> coefficients[k] * stages[k].ion[s].acceleration[c][p],
                    eachindex(stages),
                )
                ps.v[c][p] = _cold_represent(
                    T,
                    Q(ps.v[c][p]) + h * acceleration,
                    "quasineutral ion velocity",
                )
            end
        end
    end
    function advance_field(values, derivative, name)
        rates = map(derivative, stages)
        return [
            _cold_represent(
                T,
                Q(values[i]) + h * sum(k -> coefficients[k] * rates[k][i], eachindex(rates)),
                name,
            ) for i in eachindex(values)
        ]
    end
    magnetic = ntuple(Val(2)) do c
        advance_field(old.magnetic[c], stage -> stage.magnetic[c], "quasineutral magnetic field")
    end
    internal = if old.internal_energy === nothing
        nothing
    else
        result = advance_field(
            old.internal_energy,
            stage -> stage.internal,
            "quasineutral internal energy",
        )
        all(_stored_positive, result) ||
            throw(ArgumentError("quasineutral internal energy left its positive domain"))
        result
    end
    return species, magnetic, internal
end

"""
    step!(model::QuasineutralInertialHybrid, dt)

Advance synchronized particles, transverse magnetic field, and optional
electron internal energy using classical RK4. Each stage constructs its own
instantaneous CIC current, electron flow, friction, and original-row electric
solve. The exact RK4 quadrature of the Joule rate is the step's heating
receipt. A rejected stage leaves the physical state and clock intact.
"""
function step!(model::QuasineutralInertialHybrid{T}, dt::Real) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        old = _qni_state(model)
        tau = _require_finite_positive_real("quasineutral timestep", dt, T)
        clock = _validated_step_clock(old.time, old.step, tau)
        clock[1] > old.time || throw(ArgumentError("quasineutral clock must advance"))
        h = _exact_rational(tau)
        a = _qni_stage(model, old.particles, old.magnetic, old.internal_energy; rates = true)
        b = _qni_stage(model, _qni_advance(model, old, h / 2, (a,), (1,))...; rates = true)
        c = _qni_stage(model, _qni_advance(model, old, h / 2, (b,), (1,))...; rates = true)
        d = _qni_stage(model, _qni_advance(model, old, h, (c,), (1,))...; rates = true)
        updated = _qni_advance(model, old, h / 6, (a, b, c, d), (1, 2, 2, 1))
        joule = h * (a.joule + 2 * b.joule + 2 * c.joule + d.joule) / 6
        model._phase[] = _qni_phase(model, updated..., clock, tau, old; joule)
        return model
    finally
        _cold_release(model)
    end
end

"""
    quasineutral_inertial_state(model::QuasineutralInertialHybrid)

Return detached synchronized quasineutral fields, ion populations, collision
rates, and work history, including the exact last-step and cumulative Joule
heating receipts.
"""
function quasineutral_inertial_state(model::QuasineutralInertialHybrid)
    _cold_acquire(model)
    try
        s = _qni_state(model)
        cumulative = _QuasineutralEnergy(map(-, Tuple(s.energy), Tuple(s.initial_energy)))
        return deepcopy((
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
        ))
    finally
        _cold_release(model)
    end
end

"""
    quasineutral_inertial_diagnostics(model::QuasineutralInertialHybrid)

Evaluate the original field rows and signed semidiscrete energy rates at the
owned endpoint. `friction` reports the exact electron friction work, ion
recoil work and Joule heating rate, whose sum is checked to be zero.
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
        return (
            energy = deepcopy(state.energy),
            energy_rate = stage.energy_rate,
            friction = stage.friction_work,
            last_total_change = sum(state.last_energy_change),
            cumulative_total_change = sum(state.energy) - sum(state.initial_energy),
        )
    finally
        _cold_release(model)
    end
end
