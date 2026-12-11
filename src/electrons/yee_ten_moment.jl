const _YEE_PRESSURE_COMPONENTS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
const _YeeTensorSourceReceipt =
    NamedTuple{(:last, :cumulative),NTuple{2,NTuple{2,_YeeColdElectronQ}}}

struct _YeeElectronTensor{T,R,S}
    pressure_relaxation::R
    pressure::NTuple{6,Vector{T}}
    half::NTuple{6,Vector{T}}
    advected::NTuple{6,Vector{T}}
    candidate::NTuple{6,Vector{T}}
    raw::NTuple{6,Vector{_YeeColdElectronQ}}
    flux::NTuple{6,Vector{_YeeColdElectronQ}}
    source_storage::Base.RefValue{_YeeTensorSourceReceipt}
    source_inputs::S
end

struct _YeeTenMomentGyrotropization{R}
    rate::R
end

struct _YeeTenMomentGyrotropicRetention{R}
    law::R
end

struct _YeeTenMomentCombinedRelaxation{I,G}
    isotropization::I
    gyrotropization::_YeeTenMomentGyrotropization{G}
end

struct _YeeTenMomentCombinedRetention{I,G}
    isotropization::I
    gyrotropization::G
end

const _YeeTenMomentReplayedSource =
    Union{NamedTuple,_YeeTenMomentGyrotropization,_YeeTenMomentCombinedRelaxation}

function _yee_ten_moment_zero_source()
    z = zero(_YeeColdElectronQ)
    return (last = (z, z), cumulative = (z, z))
end

_yee_ten_moment_relaxation_inactive(rate::Real) = _particle_stored_zero(rate)
_yee_ten_moment_relaxation_inactive(::_YeeTenMomentReplayedSource) = false

function _yee_ten_moment_rate(value::Real, ten_moment, ::Type{T}) where {T}
    return _yee_ten_moment_fixed_rate("electron isotropization rate", value, ten_moment, T)
end

function _yee_ten_moment_fixed_rate(name, value::Real, ten_moment, ::Type{T}) where {T}
    isfinite(value) && _stored_nonnegative(value) ||
        throw(ArgumentError("$name must be finite and nonnegative"))
    _particle_stored_zero(value) && return zero(T)
    ten_moment || throw(ArgumentError("$name requires ten_moment=true"))
    rate = _require_finite_nonnegative_real(name, value, T)
    !_particle_stored_zero(rate) || throw(ArgumentError("nonzero $name must be representable"))
    return rate
end

_yee_ten_moment_rate(spec::NamedTuple, ten_moment, ::Type{T}) where {T} =
    _yee_ten_moment_state_rate("isotropization", spec, ten_moment, T)

function _yee_ten_moment_gyro_rate(value::Real, ten_moment, ::Type{T}) where {T}
    rate = _yee_ten_moment_fixed_rate("electron gyrotropization rate", value, ten_moment, T)
    return iszero(rate) ? rate : _YeeTenMomentGyrotropization(rate)
end

_yee_ten_moment_gyro_rate(spec::NamedTuple, ten_moment, ::Type{T}) where {T} =
    _YeeTenMomentGyrotropization(_yee_ten_moment_state_rate("gyrotropization", spec, ten_moment, T))

function _yee_ten_moment_state_rate(name, spec::NamedTuple, ten_moment, ::Type{T}) where {T}
    ten_moment || throw(ArgumentError("electron $name requires ten_moment=true"))
    haskey(spec, :coefficient) && length(spec) == 1 + haskey(spec, :maximum_rate) ||
        throw(ArgumentError("state-dependent $name needs coefficient and optional maximum_rate"))
    coefficient = spec.coefficient
    maximum = get(spec, :maximum_rate, nothing)
    coefficient isa Real && (maximum === nothing || maximum isa Real) ||
        throw(ArgumentError("state-dependent $name parameters must be real"))
    coefficient = _require_finite_positive_real("electron $name coefficient", coefficient, T)
    maximum_rate =
        maximum === nothing ? nothing :
        _require_finite_positive_real("electron $name maximum_rate", maximum, T)
    return (; coefficient, maximum_rate)
end

_yee_ten_moment_relaxation_setting(rate::Real) = (electron_isotropization_rate = rate,)
_yee_ten_moment_relaxation_setting(rate::NamedTuple) = (electron_isotropization_law = rate,)
_yee_ten_moment_relaxation_setting(law::_YeeTenMomentGyrotropization{<:Real}) =
    (electron_gyrotropization_rate = law.rate,)
_yee_ten_moment_relaxation_setting(law::_YeeTenMomentGyrotropization{<:NamedTuple}) =
    (electron_gyrotropization_law = law.rate,)
_yee_ten_moment_relaxation_setting(law::_YeeTenMomentCombinedRelaxation) = merge(
    _yee_ten_moment_relaxation_setting(law.isotropization),
    _yee_ten_moment_relaxation_setting(law.gyrotropization),
)

_yee_ten_moment_source_policy(::Real) = :cayley_positive_rational_isotropization
_yee_ten_moment_source_policy(::NamedTuple) = :cayley_density_temperature_isotropization_v1
_yee_ten_moment_source_policy(::_YeeTenMomentGyrotropization{<:Real}) =
    :cayley_positive_rational_gyrotropization_v1
_yee_ten_moment_source_policy(::_YeeTenMomentGyrotropization{<:NamedTuple}) =
    :cayley_density_temperature_gyrotropization_v1
_yee_ten_moment_source_policy(::_YeeTenMomentCombinedRelaxation) =
    :cayley_combined_isotropic_gyrotropic_relaxation_v1

function _yee_ten_moment_workspace(n, rate, keep_final, ::Type{T}) where {T}
    pressure() = ntuple(_ -> zeros(T, n), Val(6))
    exact() = ntuple(_ -> Vector{_YeeColdElectronQ}(undef, n), Val(6))
    source_inputs = if rate isa _YeeTenMomentReplayedSource
        first = (
            density = zeros(T, n),
            pressure = pressure(),
            magnetic = ntuple(_ -> zeros(T, n), Val(3)),
        )
        (first = first, final_pressure = keep_final ? pressure() : nothing)
    else
        nothing
    end
    return _YeeElectronTensor(
        rate,
        pressure(),
        pressure(),
        pressure(),
        pressure(),
        exact(),
        exact(),
        Ref(_yee_ten_moment_zero_source()),
        source_inputs,
    )
end

_yee_ten_moment_source_arrays(::Nothing) = ()
function _yee_ten_moment_source_arrays(inputs::NamedTuple)
    first = inputs.first
    arrays = (first.density, first.pressure..., first.magnetic...)
    final = inputs.final_pressure
    return final === nothing ? arrays : (arrays..., final...)
end

_yee_ten_moment_arrays(::Nothing) = ()
function _yee_ten_moment_arrays(w::_YeeElectronTensor)
    return (
        w.pressure...,
        w.half...,
        w.advected...,
        w.candidate...,
        w.raw...,
        w.flux...,
        _yee_ten_moment_source_arrays(w.source_inputs)...,
    )
end
_yee_ten_moment_pressure(::Nothing) = nothing
_yee_ten_moment_pressure(w::_YeeElectronTensor) = w.pressure
_electron_fluid_pressure_state(model) =
    model._tensor === nothing ? model.internal_energy : model._tensor.pressure

"""
    yee_electron_pressure_tensor(model)

Return the six stored nodal pressure components `(Pxx, Pyy, Pzz, Pxy, Pxz, Pyz)`
for a ten-moment Yee electron fluid. Set them to a strictly positive-definite
tensor before `init!`. Between accepted steps treat these arrays as read-only.
"""
function yee_electron_pressure_tensor(model::YeeColdElectronFluid)
    tensor = _yee_ten_moment_pressure(model._tensor)
    tensor === nothing && throw(ArgumentError("electron pressure tensor requires ten_moment=true"))
    return tensor
end

@inline _yee_tensor_exact(comps, i) = ntuple(c -> _exact_rational(comps[c][i]), Val(6))
@inline _yee_tensor_trace(P) = P[1] + P[2] + P[3]

function _yee_tensor_positive(P, message)
    xx, yy, zz, xy, xz, yz = P
    leading = xx * yy - xy^2
    determinant = zz * leading + 2 * xy * xz * yz - xx * yz^2 - yy * xz^2
    xx > 0 && leading > 0 && determinant > 0 || throw(ArgumentError(message))
    return nothing
end

function _yee_ten_moment_internal(g, pressure)
    n = only(g.n)
    all(c -> length(c) == n && all(isfinite, c), pressure) ||
        throw(ArgumentError("electron pressure tensor must use finite nodal components"))
    energy = zero(_YeeColdElectronQ)
    for i = 1:n
        P = _yee_tensor_exact(pressure, i)
        _yee_tensor_positive(P, "electron pressure tensor must be strictly positive definite")
        energy += _yee_tensor_trace(P)
    end
    return _exact_rational(only(g.dx)) * energy / 2
end

function _electron_fluid_internal(
    model,
    density,
    pressure::NTuple{6,Vector{T}},
    ::Type{_YeeAdiabaticElectronHistory},
) where {T}
    return _yee_ten_moment_internal(model.g, pressure)
end

function _electron_fluid_sound_squared(
    model,
    density,
    pressure::NTuple{6,Vector{T}},
    mass,
) where {T}
    value = maximum(eachindex(density)) do i
        _exact_rational(pressure[1][i]) / (mass * _exact_rational(density[i]))
    end
    return 3 * value
end

function _yee_tensor_store!(dest, i, exact, message, ::Type{T}) where {T}
    _yee_tensor_positive(
        exact,
        "ten-moment exact pressure tensor left the positive-definite domain",
    )
    native = map(x -> _cold_represent(T, x, message), exact)
    represented = map(_exact_rational, native)
    _yee_tensor_positive(
        represented,
        "ten-moment stored pressure tensor left the positive-definite domain",
    )
    for c in eachindex(dest)
        dest[c][i] = native[c]
    end
    return _yee_tensor_trace(represented) / 2
end

# Positive second-order rational approximation to exp(-x).
_yee_ten_moment_relaxation(x) = inv(1 + x * (1 + x / 2))

function _yee_ten_moment_deviator_retention(rate::Real, duration)
    _particle_stored_zero(rate) && return one(_YeeColdElectronQ)
    return _yee_ten_moment_relaxation(_exact_rational(rate) * duration)
end

function _yee_ten_moment_deviator_retention(law::_YeeTenMomentGyrotropization, duration)
    return _YeeTenMomentGyrotropicRetention(_yee_ten_moment_deviator_retention(law.rate, duration))
end

function _yee_ten_moment_deviator_retention(law::_YeeTenMomentCombinedRelaxation, duration)
    return _YeeTenMomentCombinedRetention(
        _yee_ten_moment_deviator_retention(law.isotropization, duration),
        _yee_ten_moment_deviator_retention(law.gyrotropization.rate, duration),
    )
end

function _yee_ten_moment_deviator_retention(rate::NamedTuple, duration)
    bound = rate.maximum_rate
    maximum = bound === nothing ? nothing : _exact_rational(bound)
    return (
        duration = duration,
        coefficient = 27 * _exact_rational(rate.coefficient)^2,
        maximum = maximum,
        maximum_squared = maximum === nothing ? nothing : maximum^2,
    )
end

_yee_ten_moment_node_retention(retention::_YeeColdElectronQ, trace, density, T) = retention
_yee_ten_moment_node_retention(retention::_YeeTenMomentGyrotropicRetention, trace, density, T) =
    _yee_ten_moment_node_retention(retention.law, trace, density, T)

function _yee_ten_moment_node_retention(law::NamedTuple, trace, density, ::Type{T}) where {T}
    # θ = tr(P)/(3n), so the exact square of C*n/θ^(3/2) is
    # 27*C^2*n^5/tr(P)^3. The widened root avoids overflow/underflow
    # of the native rate before the positive rational source map.
    n = density isa _YeeColdElectronQ ? density : _exact_rational(density)
    numerator = law.coefficient * n^5
    denominator = trace^3
    cap = law.maximum_squared
    rate = if cap !== nothing && numerator >= cap * denominator
        law.maximum::_YeeColdElectronQ
    else
        _scaled_positive_rational_root(T, numerator / denominator, RoundDown)
    end
    return _yee_ten_moment_relaxation(rate * law.duration)
end

function _yee_ten_moment_rotate(P, B, scale)
    # The same right-cross-product Cayley map as the shared Boris kick.
    t = map(b -> scale * b, B)
    tx, ty, tz = t
    t2 = sum(abs2, t)
    denominator = 1 + t2
    z = zero(t2)
    cross = ((z, tz, -ty), (-tz, z, tx), (ty, -tx, z))
    R = ntuple(Val(3)) do row
        ntuple(Val(3)) do col
            identity_part = row == col ? 1 - t2 : z
            (identity_part + 2 * (cross[row][col] + t[row] * t[col])) / denominator
        end
    end
    pressure_rows = ((P[1], P[4], P[5]), (P[4], P[2], P[6]), (P[5], P[6], P[3]))
    rotated_left = ntuple(Val(3)) do row
        ntuple(Val(3)) do col
            sum(k -> R[row][k] * pressure_rows[k][col], 1:3)
        end
    end
    return map(_YEE_PRESSURE_COMPONENTS) do indices
        row, col = indices
        sum(k -> rotated_left[row][k] * R[col][k], 1:3)
    end
end

function _yee_ten_moment_gyrotropic_target(P, B, trace)
    bx, by, bz = B
    xx, yy, zz, xy, xz, yz = P
    norm_squared = sum(abs2, B)
    parallel =
        (xx * bx^2 + yy * by^2 + zz * bz^2 + 2 * (xy * bx * by + xz * bx * bz + yz * by * bz)) /
        norm_squared
    perpendicular = (trace - parallel) / 2
    coefficient = (parallel - perpendicular) / norm_squared
    return map(_YEE_PRESSURE_COMPONENTS) do indices
        row, col = indices
        axis_part = coefficient * B[row] * B[col]
        row == col ? perpendicular + axis_part : axis_part
    end
end

function _yee_ten_moment_isotropic_mix(pressure, trace, retained)
    isone(retained) && return pressure
    isotropic_increment = (1 - retained) * trace / 3
    return ntuple(Val(6)) do c
        weighted = retained * pressure[c]
        c <= 3 ? weighted + isotropic_increment : weighted
    end
end

function _yee_ten_moment_gyrotropic_mix(P, rotated, B, trace, retained)
    isone(retained) && return rotated
    # The gyrotropic projection commutes with the Cayley rotation about B.
    target = _yee_ten_moment_gyrotropic_target(P, B, trace)
    relaxed = 1 - retained
    return map((a, b) -> retained * a + relaxed * b, rotated, target)
end

function _yee_ten_moment_relaxed_pressure(
    retention,
    P,
    rotated,
    B,
    trace,
    density,
    ::Bool,
    ::Type{T},
) where {T}
    retained = _yee_ten_moment_node_retention(retention, trace, density, T)
    return retention isa _YeeTenMomentGyrotropicRetention ?
           _yee_ten_moment_gyrotropic_mix(P, rotated, B, trace, retained) :
           _yee_ten_moment_isotropic_mix(rotated, trace, retained)
end

function _yee_ten_moment_relaxed_pressure(
    retention::_YeeTenMomentCombinedRetention,
    P,
    rotated,
    B,
    trace,
    density,
    no_rotation::Bool,
    ::Type{T},
) where {T}
    isotropic = _yee_ten_moment_node_retention(retention.isotropization, trace, density, T)
    no_rotation && return _yee_ten_moment_isotropic_mix(rotated, trace, isotropic)
    gyrotropic = _yee_ten_moment_node_retention(retention.gyrotropization, trace, density, T)
    target = _yee_ten_moment_gyrotropic_target(P, B, trace)
    rotated_weight = isotropic * gyrotropic
    gyro_weight = isotropic * (1 - gyrotropic)
    isotropic_increment = (1 - isotropic) * trace / 3
    # The gyro projection fixes the isotropic target. Both retentions use
    # the original trace and density, so only the complete sum is stored.
    return ntuple(Val(6)) do c
        weighted = rotated_weight * rotated[c] + gyro_weight * target[c]
        c <= 3 ? weighted + isotropic_increment : weighted
    end
end

function _yee_ten_moment_source_row!(
    dest,
    source,
    i,
    B,
    scale,
    retention,
    density,
    ::Type{T},
) where {T}
    xx, yy, zz, xy, xz, yz = map(component -> component[i], source)
    isotropic = xx == yy == zz && iszero(xy) && iszero(xz) && iszero(yz)
    no_rotation = all(iszero, B)
    if isotropic || (
        no_rotation && (
            retention isa _YeeTenMomentGyrotropicRetention ||
            (retention isa _YeeColdElectronQ && isone(retention))
        )
    )
        for c in eachindex(dest)
            dest[c][i] = source[c][i]
        end
        return (_exact_rational(xx) + _exact_rational(yy) + _exact_rational(zz)) / 2
    end
    P = map(_exact_rational, (xx, yy, zz, xy, xz, yz))
    trace = _yee_tensor_trace(P)
    rotated = no_rotation ? P : _yee_ten_moment_rotate(P, B, scale)
    updated =
        _yee_ten_moment_relaxed_pressure(retention, P, rotated, B, trace, density, no_rotation, T)
    _yee_tensor_trace(updated) == trace ||
        error("exact ten-moment pressure source did not preserve its trace")
    return _yee_tensor_store!(dest, i, updated, "ten-moment pressure after the source update", T)
end

function _yee_ten_moment_replay_half!(
    dest,
    before,
    density,
    fields,
    retention,
    scale,
    ::Type{T},
) where {T}
    energy = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        b = _cold_node_magnetic(fields, i, _cold_previous(i, length(density)))
        energy += _yee_ten_moment_source_row!(dest, before, i, b, scale, retention, density[i], T)
    end
    return energy
end

function _yee_ten_moment_publish_inputs!(tensor, density, fields, final_pressure)
    inputs = tensor.source_inputs
    inputs === nothing && return nothing
    copyto!(inputs.first.density, density)
    foreach(copyto!, inputs.first.pressure, tensor.pressure)
    foreach(copyto!, inputs.first.magnetic, fields.B)
    final = inputs.final_pressure
    final === nothing || foreach(copyto!, final, final_pressure)
    return nothing
end

function _yee_ten_moment_restore_inputs!(tensor, inputs)
    inputs === nothing && return nothing
    foreach(
        copyto!,
        _yee_ten_moment_source_arrays(tensor.source_inputs),
        _yee_ten_moment_source_arrays(inputs),
    )
    return nothing
end

_yee_ten_moment_completed_inputs(tensor, step) = iszero(step) ? nothing : tensor.source_inputs

function _yee_ten_moment_validate_source_inputs(
    model::YeeColdElectronFluid{T},
    inputs,
    pressure,
    density,
    fields,
    dt,
    step,
    receipt,
    history,
) where {T}
    tensor = model._tensor
    history isa _YeeAdiabaticElectronHistory ||
        throw(ArgumentError("ten-moment source replay requires an adiabatic energy history"))
    if iszero(step)
        inputs === nothing || throw(ArgumentError("initial ten-moment state has source operands"))
        return nothing
    end
    inputs isa typeof(tensor.source_inputs) && inputs !== nothing ||
        throw(ArgumentError("ten-moment checkpoint source operands differ from the policy"))
    count = only(model.g.n)
    all(a -> length(a) == count, _yee_ten_moment_source_arrays(inputs)) ||
        throw(DimensionMismatch("ten-moment source operands must match the grid"))
    first = inputs.first
    all(n -> isfinite(n) && n > zero(T), first.density) ||
        throw(ArgumentError("ten-moment opening source requires positive finite density"))
    all(a -> all(isfinite, a), first.magnetic) &&
        all(==(first.magnetic[1][1]), first.magnetic[1]) ||
        throw(ArgumentError("ten-moment opening source requires finite magnetic Gauss operands"))
    before = _yee_ten_moment_internal(model.g, first.pressure)
    previous_internal =
        history.initial_internal + history.cumulative.internal_change - history.last.internal_change
    before == previous_internal ||
        throw(ArgumentError("ten-moment opening pressure differs from its energy history"))

    h, dx = _exact_rational(dt), _exact_rational(only(model.g.dx))
    retention = _yee_ten_moment_deviator_retention(tensor.pressure_relaxation, h / 2)
    scale = (_exact_rational(model.electron_charge) / _exact_rational(model.electron_mass)) * h / 4
    replay = map(similar, first.pressure)
    after = _yee_ten_moment_replay_half!(
        replay,
        first.pressure,
        first.density,
        (B = first.magnetic,),
        retention,
        scale,
        T,
    )
    dx * after - before == receipt.last[1] ||
        throw(ArgumentError("ten-moment opening source storage differs from replay"))

    # The conducting path obtains this operand from the canonical heat replay.
    final = inputs.final_pressure
    if final !== nothing
        before = _yee_ten_moment_internal(model.g, final)
        after = _yee_ten_moment_replay_half!(replay, final, density, fields, retention, scale, T)
        isequal(replay, pressure) && dx * after - before == receipt.last[2] ||
            throw(ArgumentError("ten-moment closing source differs from replay"))
    end
    return nothing
end

function _yee_ten_moment_flux_row(s, w, density, i, mass)
    n = _exact_rational(density[i])
    p = _cold_vector(s.half, i)
    P = _yee_tensor_exact(w.half, i)
    mass_density = mass * n
    u = map(x -> x / mass_density, p)
    raw = map(_YEE_PRESSURE_COMPONENTS, P) do indices, pressure
        a, b = indices
        pressure + p[a] * u[b]
    end
    for c in eachindex(raw)
        w.raw[c][i] = raw[c]
    end
    px = (P[1], P[4], P[5])
    flux_p = ntuple(c -> u[1] * p[c] + px[c], Val(3))
    flux_raw = map(_YEE_PRESSURE_COMPONENTS, raw) do indices, moment
        a, b = indices
        u[1] * moment + u[a] * px[b] + u[b] * px[a]
    end
    return (; n, p, raw, flux_p, flux_raw)
end

function _yee_ten_moment_transport!(
    model::YeeColdElectronFluid{T},
    h,
    dx,
    mass,
    q,
    sound_squared,
) where {T}
    w, s, density = model._tensor, model._stage, model.density
    materialize = model._ions === nothing
    largest_u = maximum(eachindex(density)) do i
        abs(_exact_rational(s.half[1][i])) / (mass * _exact_rational(density[i]))
    end
    speed = largest_u + _scaled_positive_rational_root(T, sound_squared, RoundUp)
    h * speed < dx || throw(
        ArgumentError("ten-moment transport requires dt*(max|u_x|+max tensor wave speed) < dx"),
    )

    first_row = _yee_ten_moment_flux_row(s, w, density, 1, mass)
    left = first_row
    half = h / 2
    for i in eachindex(density)
        j = _cold_next(i, length(density))
        right = j == 1 ? first_row : _yee_ten_moment_flux_row(s, w, density, j, mass)
        s.flux[i] = half * ((left.p[1] + right.p[1]) / mass - speed * (right.n - left.n))
        for c = 1:3
            s.momentum_flux[c][i] =
                half * (left.flux_p[c] + right.flux_p[c] - speed * (right.p[c] - left.p[c]))
        end
        for c in eachindex(w.flux)
            w.flux[c][i] =
                half * (left.flux_raw[c] + right.flux_raw[c] - speed * (right.raw[c] - left.raw[c]))
        end
        materialize &&
            (s.impulse[1][i] = _cold_represent(T, q * s.flux[i], "longitudinal current impulse"))
        left = right
    end

    kinetic = internal = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        previous_index = _cold_previous(i, length(density))
        ideal_n, ideal_p, stored_kinetic = _electron_fluid_transport_row!(
            s,
            i,
            _exact_rational(density[i]),
            h,
            dx,
            mass,
            q,
            materialize,
            T,
        )
        ideal_mass_density = mass * ideal_n
        ideal_velocity = map(x -> x / ideal_mass_density, ideal_p)
        P = ntuple(Val(6)) do c
            a, b = _YEE_PRESSURE_COMPONENTS[c]
            raw = w.raw[c][i] - (w.flux[c][i] - w.flux[c][previous_index]) / dx
            raw - ideal_p[a] * ideal_velocity[b]
        end
        internal += _yee_tensor_store!(w.advected, i, P, "transported pressure tensor", T)
        kinetic += stored_kinetic
    end
    return (kinetic = dx * kinetic, internal = dx * internal)
end

function _yee_electron_conductivity(spec::NamedTuple, ::Type{T}) where {T}
    required = (:parallel, :perpendicular, :magnetic_scale)
    all(name -> haskey(spec, name), required) &&
        length(spec) == length(required) + haskey(spec, :reference_temperature) || throw(
        ArgumentError("field-aligned heat needs parallel, perpendicular and magnetic_scale"),
    )
    spec.parallel isa Real && spec.perpendicular isa Real ||
        throw(ArgumentError("field-aligned conductivities must be real"))
    parallel = _yee_electron_conductivity(spec.parallel, T)
    perpendicular = _yee_electron_conductivity(spec.perpendicular, T)
    spec.perpendicular <= spec.parallel &&
        _exact_rational(perpendicular) <= _exact_rational(parallel) ||
        throw(ArgumentError("perpendicular conductivity cannot exceed the parallel value"))

    function positive(name, value)
        value isa Real && isfinite(value) && _stored_positive(value) ||
            throw(ArgumentError("field-aligned heat $name must be finite and positive"))
        return _require_finite_positive_real(name, value, T)
    end
    magnetic_scale = positive("magnetic_scale", spec.magnetic_scale)
    reference_temperature = get(spec, :reference_temperature, nothing)
    if reference_temperature !== nothing
        reference_temperature = positive("reference_temperature", reference_temperature)
    end
    return (; parallel, perpendicular, magnetic_scale, reference_temperature)
end

_yee_conductivity_inactive(coefficient::Real) = _particle_stored_zero(coefficient)
_yee_conductivity_inactive(coefficient::NamedTuple) = _particle_stored_zero(coefficient.parallel)
_yee_field_aligned_heat(work::_YeeElectronConduction) = work.coefficient isa NamedTuple

function _yee_tensor_heat_parameters(conductivity::Real, _fields, density, h, dx, flux_cap)
    # Match the scalar Fourier energy flux at isotropy, where tr(P) = 3p.
    coefficient = 2 * h * _exact_rational(conductivity) / (3dx)
    flux_cap !== nothing ||
        2 * coefficient < dx * _exact_rational(minimum(density)) ||
        throw(
            ArgumentError("tensor heat requires 4*dt*electron_conductivity < 3*dx^2*min(density)"),
        )
    return coefficient
end

_yee_tensor_heat_parameters(spec::NamedTuple, fields, _density, h, dx, _flux_cap) =
    _yee_aligned_heat_parameters(spec, fields, 2h / (3dx))

function _yee_aligned_heat_parameters(spec, fields, factor)
    Q = _exact_rational
    parallel, perpendicular = factor * Q(spec.parallel), factor * Q(spec.perpendicular)
    contrast = parallel - perpendicular
    # Bx is constant by magnetic Gauss. The transverse components occupy faces.
    normal_scale2 =
        iszero(contrast) ? zero(_YeeColdElectronQ) :
        Q(spec.magnetic_scale)^2 + Q(first(fields.B[1]))^2
    reference = spec.reference_temperature === nothing ? nothing : Q(spec.reference_temperature)
    return (; parallel, perpendicular, contrast, normal_scale2, reference)
end

function _yee_aligned_heat_coefficient(parameters, fields, i, theta, ::Type{T}) where {T}
    coefficient = parameters.parallel
    if !iszero(parameters.contrast)
        Q = _exact_rational
        transverse2 = Q(fields.B[2][i])^2 + Q(fields.B[3][i])^2
        coefficient =
            parameters.perpendicular +
            parameters.contrast * parameters.normal_scale2 /
            (parameters.normal_scale2 + transverse2)
    end
    reference = parameters.reference
    if reference !== nothing && theta < reference
        ratio = theta / reference
        coefficient *= ratio^2 * _scaled_positive_rational_root(T, ratio, RoundDown)
    end
    return coefficient
end

_yee_tensor_face_coefficient(coefficient::Rational, fields, i, left, right, T) = coefficient

function _yee_tensor_face_coefficient(parameters::NamedTuple, fields, i, left, right, T)
    theta = parameters.reference === nothing ? nothing :
            (_yee_tensor_trace(left) + _yee_tensor_trace(right)) / 6
    return _yee_aligned_heat_coefficient(parameters, fields, i, theta, T)
end

_yee_tensor_face_transfer(coefficient, left, right, ::Nothing, ::Type) =
    (; coefficient, transfer = map((a, b) -> coefficient * (a - b), left, right))

function _yee_tensor_face_transfer(
    coefficient,
    left,
    right,
    squared_limit::_YeeColdElectronQ,
    ::Type{T},
) where {T}
    difference = map(-, left, right)
    # The off-diagonal entries occur twice in the Frobenius norm.
    norm_squared =
        sum(abs2, difference) + abs2(difference[4]) + abs2(difference[5]) + abs2(difference[6])
    if coefficient^2 * norm_squared > squared_limit
        coefficient = _scaled_positive_rational_root(T, squared_limit / norm_squared, RoundDown)
    end
    return (; coefficient, transfer = map(value -> coefficient * value, difference))
end

function _yee_tensor_heat_map!(
    visit,
    dest,
    before,
    density,
    conductivity,
    h,
    dx,
    fields,
    flux_cap,
    ::Type{T},
) where {T}
    parameters = _yee_tensor_heat_parameters(conductivity, fields, density, h, dx, flux_cap)
    # Bound sqrt(3)/2 times the full pressure-flux norm. This also bounds
    # half its absolute trace, the physical energy flux.
    squared_limit = flux_cap === nothing ? nothing : (2h * _exact_rational(flux_cap))^2 / 3
    function row(i)
        pressure = _yee_tensor_exact(before, i)
        n = _exact_rational(density[i])
        return (; pressure, n, temperature = map(p -> p / n, pressure))
    end
    function face(i, left, right)
        coefficient = _yee_tensor_face_coefficient(parameters, fields, i, left, right, T)
        return _yee_tensor_face_transfer(coefficient, left, right, squared_limit, T)
    end
    count = length(density)
    first_row, last_row = row(1), row(count)
    closing = face(count, last_row.temperature, first_row.temperature)
    current, incoming = first_row, closing
    storage = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        right = i == count ? first_row : i == count - 1 ? last_row : row(i + 1)
        previous = current.pressure
        outgoing = i == count ? closing : face(i, current.temperature, right.temperature)
        if flux_cap !== nothing || parameters isa NamedTuple
            incoming.coefficient + outgoing.coefficient < dx * current.n ||
                throw(ArgumentError("tensor heat exceeds its diffusion bound at node $i"))
        end
        candidate =
            map((p, a, b) -> p + (a - b) / dx, previous, incoming.transfer, outgoing.transfer)
        if candidate == previous
            for c in eachindex(dest)
                dest[c][i] = before[c][i]
            end
        else
            internal = _yee_tensor_store!(dest, i, candidate, "conducted pressure tensor", T)
            storage += internal - _yee_tensor_trace(candidate) / 2
        end
        visit === nothing || visit(i, outgoing.transfer, outgoing.coefficient)
        current, incoming = right, outgoing
    end
    return dx * storage
end

function _yee_fluid_stage_heat!(
    model::YeeColdElectronFluid{T},
    work::_YeeElectronConduction{C,NTuple{6,Vector{T}}},
    h,
    dx,
    fields,
) where {T,C}
    tensor = model._tensor
    before = work.candidate_before
    _yee_heat_copy!(before, tensor.advected)
    # The transport and both kinetic/current impulse inputs have finished
    # reading the first pressure stage.
    storage = _yee_tensor_heat_map!(
        nothing,
        tensor.half,
        before,
        model._stage.density,
        work.coefficient,
        h,
        dx,
        fields,
        work.flux_cap,
        T,
    )
    return _yee_fluid_heat_receipt(work, storage), tensor.half
end

function _yee_fluid_validate_heat(
    visit,
    model::YeeColdElectronFluid{T},
    work::_YeeElectronConduction{C,NTuple{6,Vector{T}}},
    before,
    history,
    density,
    pressure,
    dt,
    step;
    fields,
    source_storage,
) where {T,C}
    before_heat = _yee_ten_moment_internal(model.g, before)
    all(isfinite, history) ||
        throw(ArgumentError("ten-moment conductive storage receipts must be finite"))
    if iszero(step)
        isequal(dt, zero(T)) && all(iszero, history) && isequal(before, pressure) ||
            throw(ArgumentError("unstepped conductive pressure must match its initial state"))
        return zero(_YeeColdElectronQ)
    end

    isfinite(dt) && dt > zero(T) ||
        throw(ArgumentError("ten-moment conductive history requires a finite positive timestep"))
    h, dx = _exact_rational(dt), _exact_rational(only(model.g.dx))
    replay = ntuple(_ -> Vector{T}(undef, length(density)), Val(6))
    storage = _yee_tensor_heat_map!(
        visit,
        replay,
        before,
        density,
        work.coefficient,
        h,
        dx,
        fields,
        work.flux_cap,
        T,
    )
    storage == history.last_storage_energy &&
        (step != 1 || storage == history.cumulative_storage_energy) ||
        throw(ArgumentError("ten-moment conductive storage differs from its face update"))
    mass = _exact_rational(model.electron_mass)
    sound = max(
        _electron_fluid_sound_squared(model, density, before, mass),
        _electron_fluid_sound_squared(model, density, replay, mass),
    )
    before_source = before_heat + storage
    retention = _yee_ten_moment_deviator_retention(model._tensor.pressure_relaxation, h / 2)
    scale = (_exact_rational(model.electron_charge) / mass) * h / 4
    after_source =
        _yee_ten_moment_replay_half!(replay, replay, density, fields, retention, scale, T)
    isequal(replay, pressure) && dx * after_source - before_source == source_storage.last[2] ||
        throw(ArgumentError("stored pressure differs from conductive and final-source replay"))
    return sound
end

function _yee_fluid_heat_diagnostics(
    model::YeeColdElectronFluid{T},
    work::_YeeElectronConduction{C,NTuple{6,Vector{T}}},
) where {T,C}
    history = work.history[]
    count = only(model.g.n)
    face_energy = zeros(_YeeColdElectronQ, count)
    detailed_faces = _yee_field_aligned_heat(work) || work.flux_cap !== nothing
    face_pressure = detailed_faces ? ntuple(_ -> zeros(_YeeColdElectronQ, count), Val(6)) : nothing
    face_conductivity = detailed_faces ? zeros(_YeeColdElectronQ, count) : nothing
    dt = model.last_dt[]
    duration = _exact_rational(dt)
    conductivity_scale =
        !detailed_faces || iszero(duration) ? zero(_YeeColdElectronQ) :
        3 * _exact_rational(only(model.g.dx)) / (2duration)
    tensor = model._tensor
    _yee_fluid_validate_heat(
        model,
        work,
        work.before,
        history,
        model.density,
        tensor.pressure,
        dt,
        model.step[];
        fields = model.fields,
        source_storage = tensor.source_storage[],
    ) do i, transfer, coefficient
        face_energy[i] = _yee_tensor_trace(transfer) / 2
        if face_pressure !== nothing
            for c in eachindex(face_pressure)
                face_pressure[c][i] = transfer[c]
            end
        end
        face_conductivity === nothing || (face_conductivity[i] = conductivity_scale * coefficient)
    end
    report = merge(history, (last_face_energy = face_energy, last_duration = duration))
    detailed_faces || return report
    return merge(
        report,
        (last_face_pressure_transfer = face_pressure, last_face_conductivity = face_conductivity),
    )
end
