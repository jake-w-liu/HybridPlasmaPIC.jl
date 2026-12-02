const _YeeColdElectronQ = Rational{BigInt}
const _YeeColdElectronWork = NamedTuple{
    (
        :kinetic_change,
        :field_change,
        :lorentz_work,
        :kick_storage,
        :transport_loss,
        :transport_storage,
        :field_source,
        :charge_change,
    ),
    NTuple{8,_YeeColdElectronQ},
}

struct _YeeColdElectronHistory
    initial_kinetic::_YeeColdElectronQ
    initial_field::_YeeColdElectronQ
    initial_charge::_YeeColdElectronQ
    last::_YeeColdElectronWork
    cumulative::_YeeColdElectronWork
    continuity_error::_YeeColdElectronQ
    gauss_error::_YeeColdElectronQ
    longitudinal_ampere_error::_YeeColdElectronQ
end

const _YeeBarotropicElectronWork = @NamedTuple{
    kinetic_change::_YeeColdElectronQ,
    internal_change::_YeeColdElectronQ,
    field_change::_YeeColdElectronQ,
    lorentz_work::_YeeColdElectronQ,
    kick_storage::_YeeColdElectronQ,
    transport_work::_YeeColdElectronQ,
    transport_storage::_YeeColdElectronQ,
    field_source::_YeeColdElectronQ,
    charge_change::_YeeColdElectronQ,
}

struct _YeeBarotropicElectronHistory
    initial_kinetic::_YeeColdElectronQ
    initial_internal::_YeeColdElectronQ
    initial_field::_YeeColdElectronQ
    initial_charge::_YeeColdElectronQ
    last::_YeeBarotropicElectronWork
    cumulative::_YeeBarotropicElectronWork
    continuity_error::_YeeColdElectronQ
    gauss_error::_YeeColdElectronQ
    longitudinal_ampere_error::_YeeColdElectronQ
end

struct _YeeColdElectronStage{T}
    density::Vector{T}
    half::NTuple{3,Vector{T}}
    advected::NTuple{3,Vector{T}}
    momentum::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    impulse::NTuple{3,Vector{T}}
    donor::Vector{_YeeColdElectronQ}
    specific_momentum::NTuple{3,Vector{_YeeColdElectronQ}}
    specific_kinetic::Vector{_YeeColdElectronQ}
    flux::Vector{_YeeColdElectronQ}
    momentum_flux::NTuple{3,Vector{_YeeColdElectronQ}}
    kinetic_flux::Vector{_YeeColdElectronQ}
end

"""
    YeeColdElectronFluid(g::YeeGrid{1}; ion_charge, electron_mass, electron_charge=-1,
                         c=1, mean_electric_x=0, pressure_coefficient=0,
                         mobile_ions=nothing, ion_shape=nothing)

Finite-mass, nonrelativistic cold electrons and immobile ions coupled to
synchronized Maxwell fields on a periodic 1D Yee mesh. Electron number density
and all three components of physical momentum density live at the nodes. The
fixed ion charge is copied at construction, is nonnegative, and has one entry
per node. Seed `density`, `momentum` and `fields` before calling `init!`;
initialization computes longitudinal E from neutral periodic Gauss data.
Set positive `pressure_coefficient` to evolve a barotropic electron fluid
with pressure `pe=pressure_coefficient*density^2`, using a conservative
Rusanov flux and a separate internal-energy account.
Pass `mobile_ions` and a periodic-compatible `YeeTriangularCloud` as
`ion_shape` to evolve kinetic positive ions with the electron fluid. The fixed
`ion_charge` then represents an additional stationary charge density.

CPU Float32/Float64 only. The model rejects overlapping operations. Published
arrays may be seeded or edited before a new initialization. See
`docs/YEE_COLD_ELECTRON_FLUID.md` for the split, admission and restart contracts.
"""
struct YeeColdElectronFluid{T,I}
    g::YeeGrid{1,T}
    ion_charge::Tuple{Vararg{T}}
    electron_mass::T
    electron_charge::T
    c::T
    mean_electric_x::T
    pressure_coefficient::T
    density::Vector{T}
    momentum::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    last_dt::Base.RefValue{T}
    last_impulse::NTuple{3,Vector{T}}
    _history::Base.RefValue{Union{Nothing,_YeeColdElectronHistory,_YeeBarotropicElectronHistory}}
    _ions::I
    _stage::_YeeColdElectronStage{T}
    _cfl::T
    _busy::Threads.Atomic{Bool}
end

function YeeColdElectronFluid(
    g::YeeGrid{1,T};
    ion_charge::AbstractVector{<:Real},
    electron_mass::Real,
    electron_charge::Real = -1,
    c::Real = 1,
    mean_electric_x::Real = 0,
    pressure_coefficient::Real = 0,
    mobile_ions = nothing,
    ion_shape = nothing,
) where {T}
    g.periodic == (true,) || throw(ArgumentError("cold-electron Yee grid must be periodic"))
    n = only(g.n)
    length(ion_charge) == n ||
        throw(ArgumentError("fixed ion charge must contain one entry per Yee node"))
    ions = map(collect(ion_charge)) do value
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("fixed ion charge must be finite and nonnegative"))
        result = _require_finite_nonnegative_real("fixed ion charge", value, T)
        iszero(result) && !iszero(value) &&
            throw(ArgumentError("nonzero fixed ion charge must be representable"))
        result
    end
    mass = _require_finite_positive_real("electron mass", electron_mass, T)
    charge = _require_finite_real("electron charge", electron_charge, T)
    isfinite(electron_charge) && electron_charge < 0 && charge < zero(T) ||
        throw(ArgumentError("electron charge must be finite and strictly negative"))
    speed = _require_finite_positive_real("c", c, T)
    mean_ex = _require_finite_real("initial mean longitudinal E", mean_electric_x, T)
    pressure = _require_finite_nonnegative_real("electron pressure coefficient", pressure_coefficient, T)
    iszero(pressure) && !iszero(pressure_coefficient) &&
        throw(ArgumentError("nonzero electron pressure coefficient must be representable"))
    floats() = ntuple(_ -> zeros(T, n), 3)
    exact() = Vector{_YeeColdElectronQ}(undef, n)
    stage = _YeeColdElectronStage(
        zeros(T, n), floats(), floats(), floats(), YeeFields(g), floats(), exact(),
        ntuple(_ -> exact(), 3), exact(), exact(), ntuple(_ -> exact(), 3), exact(),
    )
    kinetic_ions = _yee_fluid_ions(g, mobile_ions, ion_shape)
    return YeeColdElectronFluid{T,typeof(kinetic_ions)}(
        g, Tuple(ions), mass, charge, speed, mean_ex, pressure, zeros(T, n), floats(), YeeFields(g),
        Ref(zero(T)), Ref(0), Ref(zero(T)), floats(),
        Ref{Union{Nothing,_YeeColdElectronHistory,_YeeBarotropicElectronHistory}}(nothing),
        kinetic_ions, stage, _yee_cfl(g, speed),
        Threads.Atomic{Bool}(false),
    )
end

_barotropic_electrons(model) = !iszero(model.pressure_coefficient)

maxwell_cfl(model::YeeColdElectronFluid) = model._cfl

function _cold_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("cold-electron fluid already has an active operation"))
    return nothing
end

_cold_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

function _cold_arithmetic(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(ArgumentError("cold-electron Yee stepping requires nearest rounding and gradual underflow"))
    return nothing
end

@inline _cold_previous(i, n) = i == 1 ? n : i - 1
@inline _cold_next(i, n) = i == n ? 1 : i + 1

function _cold_storage(model)
    s = model._stage
    nodes = (
        model.density, model.momentum..., s.density, s.half..., s.advected..., s.momentum...,
        s.donor, s.specific_momentum..., s.specific_kinetic, s.flux, s.momentum_flux...,
        s.kinetic_flux,
    )
    for a in nodes
        length(a) == only(model.g.n) || throw(DimensionMismatch("cold-electron node storage"))
    end
    for f in (model.fields, s.fields)
        _yee_check_shape(f.E, model.g, true)
        _yee_check_shape(f.B, model.g, false)
    end
    for impulse in (model.last_impulse, s.impulse)
        _yee_check_shape(impulse, model.g, true)
    end
    arrays = (
        nodes..., model.fields.E..., model.fields.B..., s.fields.E..., s.fields.B...,
        model.last_impulse..., s.impulse...,
    )
    if model._ions === nothing
        _yee_check_independent_arrays(arrays)
    else
        _yee_fluid_ion_storage(model._ions, arrays)
    end
    model.time !== model.last_dt || throw(ArgumentError("cold-electron clock fields alias"))
    return nothing
end

function _cold_fields(fields, g)
    _yee_validate_fields(fields, g)
    bx = fields.B[1]
    all(x -> x == first(bx), bx) ||
        throw(ArgumentError("periodic 1D magnetic Gauss law requires constant longitudinal B"))
    return nothing
end

function _cold_fluid_data(density, momentum, n)
    length(density) == n && all(p -> length(p) == n, momentum) ||
        throw(DimensionMismatch("cold-electron density and momentum must match the grid"))
    all(x -> isfinite(x) && x > zero(x), density) ||
        throw(ArgumentError("cold-electron density must be finite and strictly positive"))
    all(_yee_all_finite, momentum) ||
        throw(ArgumentError("cold-electron momentum must be finite"))
    return nothing
end

function _cold_represent(::Type{T}, value, what) where {T}
    result = _from_exact(T, value)
    isfinite(result) || throw(ArgumentError("cold-electron $what exceeds the storage range"))
    return result
end

function _cold_copy_fields!(dest, source)
    for c = 1:3
        copyto!(dest.E[c], source.E[c])
        copyto!(dest.B[c], source.B[c])
    end
    return nothing
end

# Sum wide dyadic samples. Summing the unreduced physical fractions directly
# would grow a denominator involving every unrelated represented density.
# Round once per local kinetic/work sample using at least 128 significant bits.
function _cold_sample(value::_YeeColdElectronQ)
    iszero(value) && return value
    numerator_abs, d = abs(numerator(value)), denominator(value)
    binade = ndigits(numerator_abs; base = 2) - ndigits(d; base = 2)
    _compare_scaled(numerator_abs, Int128(0), d, Int128(binade)) < 0 && (binade -= 1)
    quantum = binade - 127
    a, b = quantum >= 0 ? (numerator_abs, d << quantum) : (numerator_abs << -quantum, d)
    quotient, remainder = divrem(a, b)
    twice = 2remainder
    if twice > b || (twice == b && isodd(quotient))
        quotient += 1
    end
    value < 0 && (quotient = -quotient)
    return quantum >= 0 ? (quotient << quantum) // BigInt(1) : quotient // (BigInt(1) << -quantum)
end

@inline _cold_vector(a, i) = ntuple(c -> _exact_rational(a[c][i]), 3)
@inline _cold_node_charge(model, density, q, i) =
    _exact_rational(model.ion_charge[i]) + q * _exact_rational(density[i])
@inline function _electron_fluid_node_charge(model, density, q, i, dx, ion_charge)
    local_charge = _cold_node_charge(model, density, q, i)
    return ion_charge === nothing ? local_charge : local_charge + ion_charge[i] / dx
end
@inline _cold_kinetic(p, n, mass) = sum(abs2, p) / (2mass * n)

function _cold_total_kinetic(model, density, momentum)
    mass = _exact_rational(model.electron_mass)
    return _exact_rational(only(model.g.dx)) *
           sum(i -> _cold_sample(_cold_kinetic(
               _cold_vector(momentum, i), _exact_rational(density[i]), mass,
           )), eachindex(density))
end

_cold_total_field(model, fields) =
    _field_energy_rational(fields.E, fields.B, _exact_rational(model.c)^2, model.g.dx)

function _cold_total_charge(model, density, ion_charge = nothing)
    q = _exact_rational(model.electron_charge)
    base = _exact_rational(only(model.g.dx)) *
           sum(i -> _cold_node_charge(model, density, q, i), eachindex(density))
    return ion_charge === nothing ? base : base + _yee_fluid_ion_total(ion_charge)
end

function _barotropic_total_internal(model, density)
    return _exact_rational(model.pressure_coefficient) * _exact_rational(only(model.g.dx)) *
           sum(n -> abs2(_exact_rational(n)), density)
end

function _cold_gauss_error(model, density, ex, ion_charge = nothing)
    q = _exact_rational(model.electron_charge)
    dx = _exact_rational(only(model.g.dx))
    n = length(density)
    return maximum(eachindex(density)) do i
        left = _cold_previous(i, n)
        divergence = (_exact_rational(ex[i]) - _exact_rational(ex[left])) / dx
        abs(divergence - _electron_fluid_node_charge(model, density, q, i, dx, ion_charge))
    end
end

function _cold_history(model)
    history = model._history[]
    history === nothing && throw(ArgumentError("initialize the cold-electron fluid first"))
    (_barotropic_electrons(model) ? history isa _YeeBarotropicElectronHistory :
     history isa _YeeColdElectronHistory) ||
        throw(ArgumentError("electron-fluid work history differs from its pressure policy"))
    return history
end

_barotropic_live_internal(model, density, ::_YeeColdElectronHistory) = nothing
function _barotropic_live_internal(model, density, history::_YeeBarotropicElectronHistory)
    internal = _barotropic_total_internal(model, density)
    internal == history.initial_internal + history.cumulative.internal_change ||
        throw(ArgumentError("electron-fluid internal energy differs from its work history"))
    return internal
end

function _cold_live_energies(model, history, ion_charge = nothing)
    kinetic = _cold_total_kinetic(model, model.density, model.momentum)
    field = _cold_total_field(model, model.fields)
    charge = _cold_total_charge(model, model.density, ion_charge)
    kinetic == history.initial_kinetic + history.cumulative.kinetic_change &&
        field == history.initial_field + history.cumulative.field_change &&
        charge == history.initial_charge + history.cumulative.charge_change ||
        throw(ArgumentError("cold-electron state and work history differ; reinitialize edited data"))
    return kinetic, field, charge, _barotropic_live_internal(model, model.density, history)
end

function _electron_fluid_initial_history(model, candidate, ion_charge)
    z = zero(_YeeColdElectronQ)
    kinetic = _cold_total_kinetic(model, model.density, model.momentum)
    field = _cold_total_field(model, candidate)
    gauss_error = _cold_gauss_error(model, model.density, candidate.E[1], ion_charge)
    if _barotropic_electrons(model)
        work = _YeeBarotropicElectronWork(ntuple(_ -> z, 9))
        return _YeeBarotropicElectronHistory(
            kinetic, _barotropic_total_internal(model, model.density), field, z,
            work, work, z, gauss_error, z,
        )
    end
    work = _YeeColdElectronWork(ntuple(_ -> z, 8))
    return _YeeColdElectronHistory(kinetic, field, z, work, work, z, gauss_error, z)
end

function _cold_initial_electric!(
    ex, model::YeeColdElectronFluid{T}, density, primitive, ion_charge = nothing,
) where {T}
    q = _exact_rational(model.electron_charge)
    dx = _exact_rational(only(model.g.dx))
    accumulated = zero(_YeeColdElectronQ)
    total = zero(_YeeColdElectronQ)
    for i in eachindex(primitive)
        accumulated += dx * _electron_fluid_node_charge(model, density, q, i, dx, ion_charge)
        primitive[i] = accumulated
        total += accumulated
    end
    iszero(accumulated) ||
        throw(ArgumentError("periodic cold-electron initialization requires exact total neutrality"))
    offset = _exact_rational(model.mean_electric_x) - total / length(primitive)
    for i in eachindex(primitive)
        ex[i] = _cold_represent(T, primitive[i] + offset, "initial E")
    end
    return nothing
end

"""
    init!(model::YeeColdElectronFluid)

Start a synchronized trajectory from the current nodal density and momentum and
transverse fields. Impose the configured longitudinal E mean on the discrete
periodic Gauss primitive. The represented ion and electron charge must sum
exactly to zero before the longitudinal field is rounded. A successful call
resets the clock, current and work history. A failed call leaves them intact.
"""
function init!(model::YeeColdElectronFluid{T}) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)

        candidate = model._stage.fields
        _cold_copy_fields!(candidate, model.fields)
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        _cold_initial_electric!(
            candidate.E[1], model, model.density, model._stage.flux, ion_charge,
        )

        history = _electron_fluid_initial_history(model, candidate, ion_charge)
        ion_history = _yee_fluid_initial_ion_history(ions)
        copyto!(model.fields.E[1], candidate.E[1])
        for a in model.last_impulse
            fill!(a, zero(T))
        end
        model.time[] = zero(T)
        model.step[] = 0
        model.last_dt[] = zero(T)
        model._history[] = history
        _yee_fluid_publish_ions!(ions, ion_history, nothing)
        return model
    finally
        _cold_release(model)
    end
end

function _cold_force!(
    dest, source, density, fields, mass, q, half_dt, dx, ::Type{T},
) where {T}
    ratio = q / mass
    kinetic = zero(_YeeColdElectronQ)
    work = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        left = _cold_previous(i, length(density))
        e = (
            (_exact_rational(fields.E[1][left]) + _exact_rational(fields.E[1][i])) / 2,
            _exact_rational(fields.E[2][i]),
            _exact_rational(fields.E[3][i]),
        )
        b = (
            _exact_rational(fields.B[1][i]),
            (_exact_rational(fields.B[2][left]) + _exact_rational(fields.B[2][i])) / 2,
            (_exact_rational(fields.B[3][left]) + _exact_rational(fields.B[3][i])) / 2,
        )
        n = _exact_rational(density[i])
        p = _cold_vector(source, i)
        electric_force = map(x -> mass * n * x, e)
        ideal = first(_boris_kick_parts(p..., electric_force..., b..., ratio, half_dt))
        for c = 1:3
            dest[c][i] = ideal[c] == p[c] ? source[c][i] : _cold_represent(T, ideal[c], "kick momentum")
        end
        kinetic += _cold_sample(_cold_kinetic(_cold_vector(dest, i), n, mass))
        # The Cayley rotation has zero dot product with centered momentum.
        electric_work = ratio * half_dt * sum(c -> e[c] * (ideal[c] + p[c]), 1:3) / 2
        work += _cold_sample(electric_work)
    end
    return (kinetic = dx * kinetic, work = dx * work)
end

function _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, ::Type{T}) where {T}
    left = _cold_previous(i, length(s.density))
    ideal_n = ni - (s.flux[i] - s.flux[left]) / dx
    new_n = _cold_represent(T, ideal_n, "transport density")
    new_n > zero(T) ||
        throw(ArgumentError("electron-fluid transport density must remain positive in storage"))
    s.density[i] = new_n
    half_p = _cold_vector(s.half, i)
    ideal_p = ntuple(3) do c
        flux = s.momentum_flux[c]
        half_p[c] - (flux[i] - flux[left]) / dx
    end
    for c = 1:3
        s.advected[c][i] = ideal_p[c] == half_p[c] ? s.half[c][i] :
                          _cold_represent(T, ideal_p[c], "transport momentum")
    end
    stored_p = _cold_vector(s.advected, i)
    if materialize
        for c = 2:3
            impulse = q * h * (half_p[c] + stored_p[c]) / (2mass)
            s.impulse[c][i] = _cold_represent(T, impulse, "transverse current impulse")
        end
    end
    return ideal_n, ideal_p, _cold_sample(_cold_kinetic(stored_p, _exact_rational(new_n), mass))
end

function _cold_transport!(model::YeeColdElectronFluid{T}, h, dx, mass, q) where {T}
    s = model._stage
    n = model.density
    count = length(n)
    materialize = model._ions === nothing
    for i in eachindex(n)
        ni = _exact_rational(n[i])
        p = _cold_vector(s.half, i)
        s.donor[i] = h * p[1] / mass
        abs(s.donor[i]) < dx * ni ||
            throw(ArgumentError("cold-electron donor transport requires dt*abs(u_x) < dx"))
        for c = 1:3
            s.specific_momentum[c][i] = p[c] / ni
        end
        s.specific_kinetic[i] = _cold_kinetic(p, ni, mass) / ni
    end
    for i in eachindex(n)
        right = _cold_next(i, count)
        outgoing_right = max(s.donor[i], 0)
        outgoing_left = min(s.donor[right], 0)
        s.flux[i] = outgoing_right + outgoing_left
        for c = 1:3
            p = s.specific_momentum[c]
            s.momentum_flux[c][i] = outgoing_right * p[i] + outgoing_left * p[right]
        end
        k = s.specific_kinetic
        s.kinetic_flux[i] = outgoing_right * k[i] + outgoing_left * k[right]
        # The same integrated number flux drives density and longitudinal Maxwell.
        materialize &&
            (s.impulse[1][i] = _cold_represent(T, q * s.flux[i], "longitudinal current impulse"))
    end

    kinetic = zero(_YeeColdElectronQ)
    loss = zero(_YeeColdElectronQ)
    for i in eachindex(n)
        left = _cold_previous(i, count)
        ni = _exact_rational(n[i])
        ideal_n, ideal_p, stored_kinetic =
            _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, T)
        arriving_energy = ni * s.specific_kinetic[i] -
                          (s.kinetic_flux[i] - s.kinetic_flux[left]) / dx
        mixing_loss = arriving_energy - _cold_kinetic(ideal_p, ideal_n, mass)
        mixing_loss >= 0 || error("cold-electron donor mixing violated kinetic convexity")
        loss += _cold_sample(mixing_loss)
        kinetic += stored_kinetic
    end
    return (kinetic = dx * kinetic, loss = dx * loss)
end

_barotropic_sound_squared(κ, density, mass) = 2κ * _exact_rational(maximum(density)) / mass

function _barotropic_transport!(model::YeeColdElectronFluid{T}, h, dx, mass, q) where {T}
    s, density = model._stage, model.density
    κ = _exact_rational(model.pressure_coefficient)
    materialize = model._ions === nothing
    speed = _scaled_positive_rational_root(
        T, _barotropic_sound_squared(κ, density, mass), RoundUp,
    )
    for i in eachindex(density)
        ni = _exact_rational(density[i])
        s.donor[i] = _exact_rational(s.half[1][i]) / (mass * ni)
        # The barotropic flux uses pressure in the cold transport's scalar scratch.
        s.specific_kinetic[i] = κ * ni^2
    end
    speed += maximum(abs, s.donor)
    # The density update is a positive combination of this and both adjacent
    # densities when h*speed < dx and speed bounds every |u_x|.
    h * speed < dx ||
        throw(ArgumentError("barotropic electron transport requires dt*(max|u_x|+max sound speed) < dx"))
    half = h / 2
    for i in eachindex(density)
        j = _cold_next(i, length(density))
        left_n, right_n = _exact_rational(density[i]), _exact_rational(density[j])
        ul, ur = s.donor[i], s.donor[j]
        left_p, right_p = _cold_vector(s.half, i), _cold_vector(s.half, j)
        s.flux[i] = half * ((left_p[1] + right_p[1]) / mass - speed * (right_n - left_n))
        pressure = s.specific_kinetic[i] + s.specific_kinetic[j]
        for c in 1:3
            flux = left_p[c] * ul + right_p[c] * ur - speed * (right_p[c] - left_p[c])
            s.momentum_flux[c][i] = half * (c == 1 ? flux + pressure : flux)
        end
        materialize &&
            (s.impulse[1][i] = _cold_represent(T, q * s.flux[i], "longitudinal current impulse"))
    end

    kinetic = internal = ideal_energy = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        ni = _exact_rational(density[i])
        ideal_n, ideal_p, stored_kinetic =
            _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, T)
        kinetic += stored_kinetic
        internal += κ * abs2(_exact_rational(s.density[i]))
        ideal_energy += _cold_sample(_cold_kinetic(ideal_p, ideal_n, mass)) + κ * ideal_n^2
    end
    return (kinetic = dx * kinetic, internal = dx * internal, ideal_energy = dx * ideal_energy)
end

function _cold_charge_stage(model, dx, q, ions)
    s = model._stage
    old_x, new_x = model.fields.E[1], s.fields.E[1]
    impulse = s.impulse[1]
    count = length(s.density)
    z = zero(_YeeColdElectronQ)
    charge_change, continuity_max, gauss_max, ampere_max = z, z, z, z

    # Begin with the upper periodic edge, which is also the left edge of node 1.
    previous_impulse = _exact_rational(impulse[count])
    previous_field = _exact_rational(new_x[count])
    for i in eachindex(s.density)
        j = _exact_rational(impulse[i])
        field = _exact_rational(new_x[i])
        ampere = field - _exact_rational(old_x[i]) + j
        delta = q * (_exact_rational(s.density[i]) - _exact_rational(model.density[i]))
        rho = _cold_node_charge(model, s.density, q, i)
        if ions !== nothing
            delta += (ions.after[i] - ions.before[i]) / dx
            rho += ions.after[i] / dx
        end
        continuity = delta + (j - previous_impulse) / dx
        gauss = (field - previous_field) / dx - rho
        charge_change += delta
        continuity_max = max(continuity_max, abs(continuity))
        gauss_max = max(gauss_max, abs(gauss))
        ampere_max = max(ampere_max, abs(ampere))
        previous_impulse, previous_field = j, field
    end
    return (
        charge_change = dx * charge_change, continuity = continuity_max,
        gauss = gauss_max, ampere = ampere_max,
    )
end

function _cold_rest_limit(density, h, dx, c, q, mass, ion_frequency)
    # At uniform rest both transverse magnetic and electron momenta get
    # centered half kicks. Their feedback on E adds the squared Yee and
    # cold-plasma frequencies in the resulting oscillator.
    frequency_squared = (2c / dx)^2 + q^2 * _exact_rational(maximum(density)) / mass + ion_frequency
    h^2 * frequency_squared < 4 ||
        throw(ArgumentError("dt must be below the coupled cold-plasma and Yee rest limit"))
    return nothing
end

function _electron_fluid_rest_limit(model, density, h, dx, c, q, mass, ion_frequency)
    _cold_rest_limit(density, h, dx, c, q, mass, ion_frequency)
    _barotropic_electrons(model) || return nothing
    κ = _exact_rational(model.pressure_coefficient)
    frequency_squared = 4 * _barotropic_sound_squared(κ, density, mass) / dx^2 +
                        q^2 * _exact_rational(maximum(density)) / mass + ion_frequency
    h^2 * frequency_squared < 4 ||
        throw(ArgumentError("dt must be below the coupled plasma and acoustic rest limit"))
    return nothing
end

function _electron_fluid_step_history(
    old::_YeeColdElectronHistory, common, transport, kicked_energy, old_internal, charge,
)
    last = _YeeColdElectronWork((
        common.kinetic, common.field, common.lorentz, common.kick,
        transport.loss, transport.kinetic - kicked_energy + transport.loss,
        common.field_source, charge.charge_change,
    ))
    cumulative = _YeeColdElectronWork(map(+, Tuple(old.cumulative), Tuple(last)))
    return _YeeColdElectronHistory(
        old.initial_kinetic, old.initial_field, old.initial_charge, last, cumulative,
        charge.continuity, charge.gauss, charge.ampere,
    )
end

function _electron_fluid_step_history(
    old::_YeeBarotropicElectronHistory, common, transport, kicked_energy, old_internal, charge,
)
    last = _YeeBarotropicElectronWork((
        common.kinetic, transport.internal - old_internal, common.field,
        common.lorentz, common.kick,
        transport.ideal_energy - kicked_energy - old_internal,
        transport.kinetic + transport.internal - transport.ideal_energy,
        common.field_source, charge.charge_change,
    ))
    cumulative = _YeeBarotropicElectronWork(map(+, Tuple(old.cumulative), Tuple(last)))
    return _YeeBarotropicElectronHistory(
        old.initial_kinetic, old.initial_internal, old.initial_field, old.initial_charge,
        last, cumulative, charge.continuity, charge.gauss, charge.ampere,
    )
end

"""
    step!(model::YeeColdElectronFluid, dt)

Advance the coupled electron fluid and Maxwell fields by a constant timestep.
The first accepted step fixes `dt` for the trajectory. The electric stage receives
the signed face density flux and the transverse fluid current. Failed steps
leave all public state and history intact. Returns the model.
"""
function step!(model::YeeColdElectronFluid{T}, dt::Real) where {T}
    _cold_acquire(model)
    try
        old = _cold_history(model)
        _cold_arithmetic(T)
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)
        dtT = _require_finite_positive_real("dt", dt, T)
        if iszero(model.step[])
            isequal(model.time[], zero(T)) && isequal(model.last_dt[], zero(T)) ||
                throw(ArgumentError("unstepped cold-electron clock must start at zero time"))
        elseif !isequal(dtT, model.last_dt[])
            throw(ArgumentError("cold-electron time step is fixed after the first accepted step"))
        end
        time, step = _validated_step_clock(model.time[], model.step[], dtT)
        time > model.time[] || throw(ArgumentError("cold-electron clock must advance"))
        h, dx = _exact_rational(dtT), _exact_rational(only(model.g.dx))
        mass, q = _exact_rational(model.electron_mass), _exact_rational(model.electron_charge)
        c = _exact_rational(model.c)
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        ion_frequency = _yee_fluid_ion_frequency(ions === nothing ? nothing : ions.species, dx)
        _electron_fluid_rest_limit(model, model.density, h, dx, c, q, mass, ion_frequency)
        old_kinetic, old_field, _, old_internal = _cold_live_energies(model, old, ion_charge)
        old_ion_energy = ions === nothing ? nothing : _yee_fluid_live_ion_energy(ions)

        s = model._stage
        first_kick = _cold_force!(
            s.half, model.momentum, model.density, model.fields, mass, q, h / 2, dx, T,
        )
        transport = _barotropic_electrons(model) ? _barotropic_transport!(model, h, dx, mass, q) :
                    _cold_transport!(model, h, dx, mass, q)
        _electron_fluid_rest_limit(model, s.density, h, dx, c, q, mass, ion_frequency)
        first_ion_work = if ions === nothing
            nothing
        else
            value = _yee_fluid_ion_drift!(ions, model.fields, model.g, h, dx)
            _yee_fluid_sum_impulses!(model, ions, h, mass, q)
            value
        end
        _yee_validate_impulse(s.impulse, model.g)
        _yee_candidate_step!(s.fields, model.fields, model.g, dtT, model.c, s.impulse)
        _cold_fields(s.fields, model.g)
        final_kick = _cold_force!(
            s.momentum, s.advected, s.density, s.fields, mass, q, h / 2, dx, T,
        )

        charge = _cold_charge_stage(model, dx, q, ions)
        lorentz = first_kick.work + final_kick.work
        field_source = _yee_source_work_rational(
            model.fields.E, s.fields.E, s.impulse, only(model.g.dx),
        )
        ion_history = if ions === nothing
            nothing
        else
            _yee_fluid_ion_finish!(
                model, ions, old_ion_energy, first_ion_work, field_source, h, dx, mass, q,
            )
        end
        common = (
            kinetic = final_kick.kinetic - old_kinetic,
            field = _cold_total_field(model, s.fields) - old_field,
            lorentz = lorentz,
            kick = first_kick.kinetic - old_kinetic + final_kick.kinetic - transport.kinetic - lorentz,
            field_source = field_source,
        )
        history = _electron_fluid_step_history(
            old, common, transport, first_kick.kinetic, old_internal, charge,
        )

        copyto!(model.density, s.density)
        for c = 1:3
            copyto!(model.momentum[c], s.momentum[c])
            copyto!(model.last_impulse[c], s.impulse[c])
        end
        _cold_copy_fields!(model.fields, s.fields)
        model.time[] = time
        model.step[] = step
        model.last_dt[] = dtT
        model._history[] = history
        _yee_fluid_publish_ions!(ions, ion_history, ions === nothing ? nothing : ions.candidate)
        return model
    finally
        _cold_release(model)
    end
end

function _cold_work_diagnostics(work::_YeeColdElectronWork)
    return merge(work, (
        field_residual = work.field_change + work.field_source,
        force_source_residual = work.lorentz_work - work.field_source,
        physical_total_change = work.kinetic_change + work.field_change,
    ))
end

function _cold_work_diagnostics(work::_YeeBarotropicElectronWork)
    return merge(work, (
        field_residual = work.field_change + work.field_source,
        force_source_residual = work.lorentz_work - work.field_source,
        physical_total_change = work.kinetic_change + work.internal_change + work.field_change,
    ))
end

"""
    yee_cold_electron_diagnostics(model)

Return signed field, Lorentz, transport and storage terms for the last accepted
step and cumulatively, with separate maximum absolute represented continuity,
Gauss and longitudinal Ampère residuals. Work is per unit transverse area and
positive field source work leaves the field. Values are rational to retain
range and cancellation in the diagnostic totals. The local non-dyadic fluid
energy/work samples are rounded before accumulation.
"""
function yee_cold_electron_diagnostics(model::YeeColdElectronFluid)
    _cold_acquire(model)
    try
        _cold_arithmetic(eltype(model.density))
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)
        history = deepcopy(_cold_history(model))
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        kinetic, field, charge, internal = _cold_live_energies(model, history, ion_charge)
        _cold_gauss_error(model, model.density, model.fields.E[1], ion_charge) == history.gauss_error ||
            throw(ArgumentError("cold-electron Gauss receipt differs from the stored fields"))
        result = (
            time = model.time[], step = model.step[],
            kinetic_energy = kinetic,
            field_energy = field,
            charge = charge,
            last = _cold_work_diagnostics(history.last),
            cumulative = _cold_work_diagnostics(history.cumulative),
            continuity_error = history.continuity_error,
            gauss_error = history.gauss_error,
            longitudinal_ampere_error = history.longitudinal_ampere_error,
        )
        _barotropic_electrons(model) && (result = merge(result, (internal_energy = internal,)))
        ions === nothing && return result
        return _yee_fluid_ion_diagnostics(result, ions)
    finally
        _cold_release(model)
    end
end
