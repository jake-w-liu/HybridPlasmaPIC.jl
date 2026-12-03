const _YEE_PRESSURE_COMPONENTS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
const _YeeTensorSourceReceipt =
    NamedTuple{(:last, :cumulative),NTuple{2,NTuple{2,_YeeColdElectronQ}}}

struct _YeeElectronTensor{T}
    isotropization_rate::T
    pressure::NTuple{6,Vector{T}}
    half::NTuple{6,Vector{T}}
    advected::NTuple{6,Vector{T}}
    candidate::NTuple{6,Vector{T}}
    raw::NTuple{6,Vector{_YeeColdElectronQ}}
    flux::NTuple{6,Vector{_YeeColdElectronQ}}
    source_storage::Base.RefValue{_YeeTensorSourceReceipt}
end

function _yee_ten_moment_zero_source()
    z = zero(_YeeColdElectronQ)
    return (last = (z, z), cumulative = (z, z))
end

function _yee_ten_moment_workspace(n, rate::T) where {T}
    pressure() = ntuple(_ -> zeros(T, n), Val(6))
    exact() = ntuple(_ -> Vector{_YeeColdElectronQ}(undef, n), Val(6))
    return _YeeElectronTensor(
        rate,
        pressure(),
        pressure(),
        pressure(),
        pressure(),
        exact(),
        exact(),
        Ref(_yee_ten_moment_zero_source()),
    )
end

_yee_ten_moment_arrays(::Nothing) = ()
_yee_ten_moment_arrays(w::_YeeElectronTensor) =
    (w.pressure..., w.half..., w.advected..., w.candidate..., w.raw..., w.flux...)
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

function _yee_ten_moment_deviator_retention(w::_YeeElectronTensor, duration)
    _particle_stored_zero(w.isotropization_rate) && return one(_YeeColdElectronQ)
    x = _exact_rational(w.isotropization_rate) * duration
    # Positive second-order rational approximation to exp(-x).
    return inv(1 + x * (1 + x / 2))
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

function _yee_ten_moment_source_row!(dest, source, i, B, scale, retention, ::Type{T}) where {T}
    xx, yy, zz, xy, xz, yz = map(component -> component[i], source)
    isotropic = xx == yy == zz && iszero(xy) && iszero(xz) && iszero(yz)
    no_rotation = all(iszero, B)
    if isotropic || (no_rotation && isone(retention))
        for c in eachindex(dest)
            dest[c][i] = source[c][i]
        end
        return (_exact_rational(xx) + _exact_rational(yy) + _exact_rational(zz)) / 2
    end
    P = map(_exact_rational, (xx, yy, zz, xy, xz, yz))
    trace = _yee_tensor_trace(P)
    rotated = no_rotation ? P : _yee_ten_moment_rotate(P, B, scale)
    updated = if isone(retention)
        rotated
    else
        # Isotropy commutes with the magnetic rotation. Keep both terms exact
        # until the shared storage step.
        isotropic_increment = (1 - retention) * trace / 3
        ntuple(Val(6)) do c
            weighted = retention * rotated[c]
            c <= 3 ? weighted + isotropic_increment : weighted
        end
    end
    _yee_tensor_trace(updated) == trace ||
        error("exact ten-moment pressure source did not preserve its trace")
    return _yee_tensor_store!(dest, i, updated, "ten-moment pressure after the source update", T)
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
        ArgumentError("field-aligned tensor heat needs parallel, perpendicular and magnetic_scale"),
    )
    spec.parallel isa Real && spec.perpendicular isa Real ||
        throw(ArgumentError("field-aligned tensor conductivities must be real"))
    parallel = _yee_electron_conductivity(spec.parallel, T)
    perpendicular = _yee_electron_conductivity(spec.perpendicular, T)
    spec.perpendicular <= spec.parallel &&
        _exact_rational(perpendicular) <= _exact_rational(parallel) ||
        throw(ArgumentError("perpendicular tensor conductivity cannot exceed the parallel value"))

    function positive(name, value)
        value isa Real && isfinite(value) && _stored_positive(value) ||
            throw(ArgumentError("tensor heat $name must be finite and positive"))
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
_yee_tensor_aligned_heat(work::_YeeElectronConduction) = work.coefficient isa NamedTuple

function _yee_tensor_heat_parameters(conductivity::Real, _fields, density, h, dx)
    # Match the scalar Fourier energy flux at isotropy, where tr(P) = 3p.
    coefficient = 2 * h * _exact_rational(conductivity) / (3dx)
    2 * coefficient < dx * _exact_rational(minimum(density)) || throw(
        ArgumentError("tensor heat requires 4*dt*electron_conductivity < 3*dx^2*min(density)"),
    )
    return coefficient
end

function _yee_tensor_heat_parameters(spec::NamedTuple, fields, _density, h, dx)
    Q = _exact_rational
    factor = 2h / (3dx)
    parallel, perpendicular = factor * Q(spec.parallel), factor * Q(spec.perpendicular)
    contrast = parallel - perpendicular
    # Bx is constant by magnetic Gauss. The transverse components occupy faces.
    normal_scale2 =
        iszero(contrast) ? zero(_YeeColdElectronQ) :
        Q(spec.magnetic_scale)^2 + Q(first(fields.B[1]))^2
    reference = spec.reference_temperature === nothing ? nothing : Q(spec.reference_temperature)
    return (; parallel, perpendicular, contrast, normal_scale2, reference)
end

_yee_tensor_face_coefficient(coefficient::Rational, fields, i, left, right, T) = coefficient

function _yee_tensor_face_coefficient(
    parameters::NamedTuple,
    fields,
    i,
    left,
    right,
    ::Type{T},
) where {T}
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
    if reference !== nothing
        theta = (_yee_tensor_trace(left) + _yee_tensor_trace(right)) / 6
        if theta < reference
            ratio = theta / reference
            coefficient *= ratio^2 * _scaled_positive_rational_root(T, ratio, RoundDown)
        end
    end
    return coefficient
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
    ::Type{T},
) where {T}
    parameters = _yee_tensor_heat_parameters(conductivity, fields, density, h, dx)
    function row(i)
        pressure = _yee_tensor_exact(before, i)
        n = _exact_rational(density[i])
        return (; pressure, n, temperature = map(p -> p / n, pressure))
    end
    function face(i, left, right)
        coefficient = _yee_tensor_face_coefficient(parameters, fields, i, left, right, T)
        return (; coefficient, transfer = map((a, b) -> coefficient * (a - b), left, right))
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
        if parameters isa NamedTuple
            incoming.coefficient + outgoing.coefficient < dx * current.n || throw(
                ArgumentError("field-aligned tensor heat exceeds its diffusion bound at node $i"),
            )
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
    storage =
        _yee_tensor_heat_map!(visit, replay, before, density, work.coefficient, h, dx, fields, T)
    storage == history.last_storage_energy &&
        (step != 1 || storage == history.cumulative_storage_energy) ||
        throw(ArgumentError("ten-moment conductive storage differs from its face update"))
    mass = _exact_rational(model.electron_mass)
    sound = max(
        _electron_fluid_sound_squared(model, density, before, mass),
        _electron_fluid_sound_squared(model, density, replay, mass),
    )
    before_source = before_heat + storage
    retention = _yee_ten_moment_deviator_retention(model._tensor, h / 2)
    scale = (_exact_rational(model.electron_charge) / mass) * h / 4
    after_source = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        b = _cold_node_magnetic(fields, i, _cold_previous(i, length(density)))
        after_source += _yee_ten_moment_source_row!(replay, replay, i, b, scale, retention, T)
    end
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
    aligned = _yee_tensor_aligned_heat(work)
    face_pressure = aligned ? ntuple(_ -> zeros(_YeeColdElectronQ, count), Val(6)) : nothing
    face_conductivity = aligned ? zeros(_YeeColdElectronQ, count) : nothing
    dt = model.last_dt[]
    duration = _exact_rational(dt)
    conductivity_scale =
        !aligned || iszero(duration) ? zero(_YeeColdElectronQ) :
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
    aligned || return report
    return merge(
        report,
        (last_face_pressure_transfer = face_pressure, last_face_conductivity = face_conductivity),
    )
end
