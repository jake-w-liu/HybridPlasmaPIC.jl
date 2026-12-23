const _QuasineutralQ = Rational{BigInt}
const _QuasineutralEnergy = @NamedTuple{
    ion::_QuasineutralQ,
    electron_bulk::_QuasineutralQ,
    magnetic::_QuasineutralQ,
    internal::_QuasineutralQ,
}

const _QuasineutralConduction = @NamedTuple{
    last_nodal_heat::Vector{_QuasineutralQ},
    last_entropy_production::_QuasineutralQ,
    cumulative_entropy_production::_QuasineutralQ,
    last_other_internal_work::_QuasineutralQ,
    last_internal_rounding::_QuasineutralQ,
}

@inline _qni_cross(a, b) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# The oriented edge stencil is one spline degree below the node stencil.
# Its negative divergence is the derivative with respect to x/dx. Retain
# repeated periodic indices, including both ends of a wrapped short ring.
@inline function _qni_stencil(shape::CIC, s, vx)
    base, weights = _stencil1d(shape, s)
    if iszero(last(weights)) && vx < 0
        base -= 1
        weights = (zero(s), one(s))
    end
    return base, weights, (one(s),)
end

@inline function _qni_stencil(shape::TSC, s, vx)
    base, weights = _stencil1d(shape, s)
    return base, weights, _cic_weights(s - 1 // 2, base)
end

@inline function _qni_stencil(shape::PCS, s, vx)
    base, weights = _stencil1d(shape, s)
    return base, weights, _tsc_weights(s - 1 // 2, base + 1)
end

@inline function _qni_gather(values, indices, weights)
    result = weights[1] * values[indices[1]]
    for k = 2:length(weights)
        result += weights[k] * values[indices[k]]
    end
    return result
end

@inline function _qni_marker_stencil(ps, p, dx, count, shape)
    base, weights, faces = _qni_stencil(shape, _exact_rational(ps.x[1][p]) / dx, ps.v[1][p])
    return ntuple(k -> mod1(base + k, count), Val(width(shape))), weights, faces
end

@inline function _qni_marker_sample(ps, p, magnetic, Bx, dx, count, shape)
    velocity = ntuple(c -> _exact_rational(ps.v[c][p]), Val(3))
    indices, weights, faces = _qni_marker_stencil(ps, p, dx, count, shape)
    By, Bz = map(a -> _qni_gather(a, indices, weights), magnetic)
    return indices, weights, faces, velocity, _qni_cross(velocity, (Bx, By, Bz))
end

const _QuasineutralStencil{W} = Tuple{NTuple{W,Int},NTuple{W,_PreparedRational}}

function _qni_marker_stencils(ps, dx, count, shape)
    stencils = Vector{_QuasineutralStencil{width(shape)}}(undef, length(ps.weight))
    for p in eachindex(stencils)
        indices, weights, _ = _qni_marker_stencil(ps, p, dx, count, shape)
        stencils[p] = (indices, map(_PreparedRational, weights))
    end
    return stencils
end

# The nodal fields of one stage and the stencils of one population. Exact fractions of the
# fields are long, so a rate is evaluated only where it is needed, in the numbers of its maker.
struct _QuasineutralIonRates{P<:ParticleSet{1},W,D}
    particles::P
    ratio::_PreparedRational
    stencils::Vector{_QuasineutralStencil{W}}
    force::NTuple{3,Vector{_PreparedRational}}
    magnetic::NTuple{2,Vector{_PreparedRational}}
    guide::_PreparedRational
    drag::D
end

@inline function _qni_marker_gather(number::N, values, stencil) where {N}
    indices, weights = stencil
    return +(map((i, a) -> number(a) * number(values[i]), indices, weights)...)
end

# The velocity along the line and the three accelerations of a marker.
@inline function _qni_marker_rates(number::N, rates::_QuasineutralIonRates, p) where {N}
    stencil = rates.stencils[p]
    velocity = map(v -> number(v[p]), rates.particles.v)
    By, Bz = map(values -> _qni_marker_gather(number, values, stencil), rates.magnetic)
    rotation = _qni_cross(velocity, (number(rates.guide), By, Bz))
    force = map(values -> _qni_marker_gather(number, values, stencil), rates.force)
    return velocity[1], map((a, b) -> number(rates.ratio) * (a + b), force, rotation)...
end

# The exact part of the accelerations that comes from friction. It gathers the nodal drag with
# the deposit stencil, so its marker sum is the exact adjoint of the nodal electron force.
function _qni_marker_drag(rates::_QuasineutralIonRates, p)
    indices, weights = rates.stencils[p]
    exact = map(a -> a.exact, weights)
    return map(values -> rates.ratio.exact * _qni_gather(values, indices, exact), rates.drag)
end

# Each forward band holds one oriented copy of each marker product.
# A link returning to its origin contributes twice on the diagonal.
@inline function _qni_response(diagonal, bands, values, i)
    count = length(diagonal)
    result = diagonal[i] * values[i]
    for d in eachindex(bands)
        j = mod1(i - d, count)
        result += bands[d][j] * values[j] + bands[d][i] * values[mod1(i + d, count)]
    end
    return result
end

@inline function _qni_column_rows(i, n, b)
    last_local = min(n, i + b)
    return Iterators.flatten(((i+1):last_local, max(last_local + 1, n - b + 1):n))
end

@inline _qni_band_slot(i, j, n, b) = j - i <= b ? j - i : b + n - j + 1

# Ordered LDLᵀ elimination of a periodic band matrix. The only fill outside
# the next b rows belongs to the final b wrap rows. Store both sets once,
# even for n <= 2b, and reuse the same factors for both transverse loads.
function _qni_cyclic_solve(diagonal, bands::NTuple{B,Vector{_QuasineutralQ}}, loads) where {B}
    B == 1 && return _qni_tridiagonal_solve(diagonal, only(bands), loads)
    n = length(diagonal)
    pivots = copy(diagonal)
    links = zeros(_QuasineutralQ, 2B, n)
    for i = 1:n, d = 1:B
        j = mod1(i + d, n)
        if i == j
            pivots[i] += 2 * bands[d][i]
        else
            lo, hi = minmax(i, j)
            links[_qni_band_slot(lo, hi, n, B), lo] += bands[d][i]
        end
    end
    solutions = map(copy, loads)
    for i = 1:n
        pivot = pivots[i]
        pivot > 0 || throw(ArgumentError("quasineutral field pivot is not positive"))
        rows = _qni_column_rows(i, n, B)
        for j in rows
            slot = _qni_band_slot(i, j, n, B)
            entry = links[slot, i]
            iszero(entry) && continue
            factor = entry / pivot
            pivots[j] -= factor * entry
            for k in rows
                k > j || continue
                links[_qni_band_slot(j, k, n, B), j] -=
                    factor * links[_qni_band_slot(i, k, n, B), i]
            end
            links[slot, i] = factor
            for rhs in solutions
                rhs[j] -= factor * rhs[i]
            end
        end
        for rhs in solutions
            rhs[i] /= pivot
        end
    end
    for i = n:-1:1, j in _qni_column_rows(i, n, B)
        factor = links[_qni_band_slot(i, j, n, B), i]
        iszero(factor) && continue
        for rhs in solutions
            rhs[i] -= factor * rhs[j]
        end
    end
    return solutions
end

function _qni_tridiagonal_solve(diagonal, edge, loads)
    count = length(diagonal)
    if count == 2
        cross = edge[1] + edge[2]
        determinant = diagonal[1] * diagonal[2] - cross^2
        diagonal[1] > 0 && determinant > 0 ||
            throw(ArgumentError("quasineutral two-node field matrix is not positive"))
        return map(loads) do load
            [
                (diagonal[2] * load[1] - cross * load[2]) / determinant,
                (diagonal[1] * load[2] - cross * load[1]) / determinant,
            ]
        end
    end

    # Eliminate the open tail with an exact tridiagonal factorization. The
    # first node closes the periodic system through a scalar Schur complement.
    size_tail = count - 1
    pivots = diagonal[2:end]
    first_edge, last_edge = edge[1], edge[end]
    lower = Vector{_QuasineutralQ}(undef, size_tail - 1)
    for i in eachindex(lower)
        pivots[i] > 0 || throw(ArgumentError("quasineutral field pivot is not positive"))
        lower[i] = edge[i+1] / pivots[i]
        pivots[i+1] -= lower[i] * edge[i+1]
    end
    pivots[end] > 0 || throw(ArgumentError("quasineutral field pivot is not positive"))
    function solve_tail!(rhs)
        for i in eachindex(lower)
            rhs[i+1] -= lower[i] * rhs[i]
        end
        for i in eachindex(rhs)
            rhs[i] /= pivots[i]
        end
        for i in reverse(eachindex(lower))
            rhs[i] -= lower[i] * rhs[i+1]
        end
        return rhs
    end
    response = zeros(_QuasineutralQ, size_tail)
    response[1], response[end] = first_edge, last_edge
    solve_tail!(response)
    schur = diagonal[1] - first_edge * response[1] - last_edge * response[end]
    schur > 0 || throw(ArgumentError("quasineutral field Schur complement is not positive"))
    return map(loads) do load
        # The tail solve and Schur correction can write the result directly.
        output = similar(load)
        copyto!(output, 2, load, 2, size_tail)
        tail = view(output, 2:count)
        solve_tail!(tail)
        first_value = (load[1] - first_edge * tail[1] - last_edge * tail[end]) / schur
        output[1] = first_value
        for i in eachindex(tail)
            tail[i] -= response[i] * first_value
        end
        output
    end
end

function _qni_ion_moments!(
    density,
    current,
    flow,
    current_rate,
    diagonal,
    edge,
    species,
    magnetic,
    Bx,
    dx,
    shape;
    partial = nothing,
)
    Q = _exact_rational
    count = length(density)
    inv_dx = inv(dx)
    for (s, ps) in enumerate(species)
        # Frictional populations also keep their own charge, current and
        # electric response, accumulated from the same marker samples.
        own = partial === nothing ? nothing : partial[s]
        q, ratio = Q(ps.q), Q(ps.q) / Q(ps.m)
        for p in eachindex(ps.weight)
            weight = Q(ps.weight[p])
            iszero(weight) && continue
            indices, weights, faces, v, magnetic_acceleration =
                _qni_marker_sample(ps, p, magnetic, Bx, dx, count, shape)
            charge = q * weight * inv_dx
            force = charge * ratio
            for k in eachindex(weights)
                i, a = indices[k], weights[k]
                node_charge = charge * a
                node_force = force * a
                self = node_force * a
                density[i] += node_charge
                diagonal[i] += self
                if own !== nothing
                    own.density[i] += node_charge
                    own.diagonal[i] += self
                end
                for l = (k+1):length(weights)
                    link = node_force * weights[l]
                    edge[l-k][i] += link
                    own === nothing || (own.edge[l-k][i] += link)
                end
                for c = 1:3
                    contribution = node_charge * v[c]
                    current[c][i] += contribution
                    own === nothing || (own.current[c][i] += contribution)
                    current_rate[c][i] += node_force * magnetic_acceleration[c]
                end
            end
            axial = charge * v[1]
            for k in eachindex(faces)
                i, j = indices[k], indices[k+1]
                crossing = axial * faces[k]
                flow[i] += crossing
                crossing_rate = crossing * inv_dx
                for c = 1:3
                    momentum = crossing_rate * v[c]
                    current_rate[c][i] -= momentum
                    current_rate[c][j] += momentum
                end
            end
        end
    end
    return nothing
end

_qni_scaled_drag(rate::Real, mass) = mass * _exact_rational(rate)
_qni_scaled_drag(rate::NamedTuple, mass) = (
    parallel = mass * _exact_rational(rate.parallel),
    perpendicular = mass * _exact_rational(rate.perpendicular),
)

@inline _qni_drag_vector(rate::Real, relative, Bx, magnetic, i) = map(v -> rate * v, relative)

function _qni_drag_vector(rate::NamedTuple, relative, Bx, magnetic, i)
    all(iszero, relative) && return relative
    B = (Bx, magnetic[1][i], magnetic[2][i])
    strength = sum(abs2, B)
    strength > 0 || throw(
        ArgumentError(
            "quasineutral anisotropic drag needs a magnetic direction at every drifting node",
        ),
    )
    projection = (rate.parallel - rate.perpendicular) * sum(c -> B[c] * relative[c], 1:3) / strength
    return ntuple(c -> rate.perpendicular * relative[c] + projection * B[c], Val(3))
end

# The same mass-scaled drag vector Gₛ=mₑ Cₛ Δₛ is used by every channel:
# electron force −ρₛ Gₛ, ion current response Aₛ Gₛ, marker recoil and
# electron heating ρₛ Δₛ⋅Gₛ. A population without nodal support has no drag.
function _qni_friction(rates, moments, electron, mass, Bx, magnetic)
    count = length(first(electron))
    blank() = zeros(_QuasineutralQ, count)
    force = ntuple(_ -> blank(), Val(3))
    current_rate = ntuple(_ -> blank(), Val(3))
    heating = blank()
    drag = map(rates, moments) do rate, own
        own === nothing && return nothing
        coefficient = _qni_scaled_drag(rate, mass)
        nodal_drag = ntuple(_ -> blank(), Val(3))
        for i = 1:count
            density = own.density[i]
            density > 0 || continue
            relative = ntuple(c -> electron[c][i] - own.current[c][i] / density, Val(3))
            value = _qni_drag_vector(coefficient, relative, Bx, magnetic, i)
            heat = density * sum(c -> relative[c] * value[c], 1:3)
            heat >= 0 || error("exact quasineutral drag produced negative Joule heating")
            heating[i] += heat
            for c = 1:3
                nodal_drag[c][i] = value[c]
                force[c][i] -= density * value[c]
            end
        end
        for i = 1:count, c = 1:3
            current_rate[c][i] += _qni_response(own.diagonal, own.edge, nodal_drag[c], i)
        end
        nodal_drag
    end
    return (; force, current_rate, heating, drag)
end

function _qni_ion_rates(species, E, magnetic, Bx, dx, friction, shape)
    Q, prepared = _exact_rational, values -> map(_PreparedRational, values)
    count = length(E[1])
    electric, centered, guide = map(prepared, E), map(prepared, magnetic), _PreparedRational(Bx)
    return map(eachindex(species)) do s
        ps = species[s]
        stencils = _qni_marker_stencils(ps, dx, count, shape)
        drag = friction === nothing ? nothing : friction.drag[s]
        force = drag === nothing ? electric : map((a, b) -> prepared(a + b), E, drag)
        ratio = _PreparedRational(Q(ps.q) / Q(ps.m))
        _QuasineutralIonRates(ps, ratio, stencils, force, centered, guide, drag)
    end
end

# A positive face flux carries heat from node i to its periodic successor.
# The difference of those fluxes is power per node, before division by dx.
function _qni_heat_face(i, j, pressure, temperature, parameters, fields, limit, ::Type{T}) where {T}
    left, right = temperature[i], temperature[j]
    coefficient = if parameters isa NamedTuple
        theta = parameters.reference === nothing ? nothing : (left + right) / 2
        _yee_aligned_heat_coefficient(parameters, fields, i, theta, T)
    else
        parameters
    end
    classical = coefficient * (left - right)
    if limit === nothing || iszero(classical)
        return (; coefficient, flux = classical)
    end
    donor = classical > 0 ? i : j
    # Square the full dimensional cap before taking a bounded root. Neither
    # the hot pressure nor the thermal speed needs to fit a grid scalar.
    squared = limit * pressure[donor]^2 * temperature[donor]
    cap = _scaled_positive_rational_root(T, squared, RoundDown)
    flux = classical * cap / (cap + abs(classical))
    abs(flux) < cap || error("quasineutral heat transfer exceeded the hot-donor cap")
    return (; coefficient, flux)
end

function _qni_conductive_heat!(
    internal_rate,
    pressure,
    density,
    model,
    edge_magnetic,
    dx,
    heat_dt,
    detailed,
)
    Q = _exact_rational
    T = typeof(model.electron_mass)
    conductivity = model.electron_conductivity
    temperature = map(/, pressure, density)
    all(>(0), temperature) ||
        throw(ArgumentError("quasineutral conduction requires positive electron temperature"))
    # By and Bz are the actual stage edge fields, not nodal interpolants.
    fields = (B = ((model.guide_field,), edge_magnetic...),)
    parameters = if conductivity isa NamedTuple
        _yee_aligned_heat_parameters(conductivity, fields, inv(dx))
    else
        Q(conductivity) / dx
    end
    alpha = model.electron_heat_flux_limit
    limit = alpha === nothing ? nothing : Q(alpha)^2 / Q(model.electron_mass)
    face(i, j) = _qni_heat_face(i, j, pressure, temperature, parameters, fields, limit, T)
    count = length(temperature)
    closing = face(count, 1)
    incoming = closing
    row_scale = if parameters isa NamedTuple && heat_dt !== nothing
        heat_dt * (Q(model.adiabatic_index) - 1)
    else
        nothing
    end
    faces = if detailed && _qni_variable_heat(model)
        (face_conductivity = similar(internal_rate), face_heat_flux = similar(internal_rate))
    else
        nothing
    end
    heat = similar(internal_rate)
    entropy = zero(_QuasineutralQ)
    for i in eachindex(temperature)
        right = _cold_next(i, count)
        a, b = temperature[i], temperature[right]
        difference = a - b
        outgoing = i == count ? closing : face(i, right)
        if row_scale !== nothing
            row_scale * (incoming.coefficient + outgoing.coefficient) < dx * density[i] ||
                throw(ArgumentError("quasineutral heat exceeds the diffusion bound at node $i"))
        end
        if faces !== nothing
            faces.face_conductivity[i] = dx * outgoing.coefficient
            faces.face_heat_flux[i] = outgoing.flux
        end
        heat[i] = incoming.flux - outgoing.flux
        internal_rate[i] += heat[i] / dx
        # Unrounded quotients would make the sum grow with the grid and every step.
        iszero(difference) ||
            (entropy += _round_significant(outgoing.flux * difference / (a * b), 128))
        incoming = outgoing
    end
    iszero(sum(heat)) && entropy >= 0 ||
        error("exact quasineutral heat flux violates energy or entropy balance")
    return (; nodal_heat_rate = heat, entropy_rate = entropy, faces)
end

function _qni_stage(model, species, magnetic, internal; rates, balance = false, heat_dt = nothing)
    Q = _exact_rational
    mass, Bx = Q(model.electron_mass), Q(model.guide_field)
    count = only(model.g.n)
    dx = Q(only(model.g.L)) / count
    blank() = zeros(_QuasineutralQ, count)
    bands() = ntuple(_ -> blank(), Val(width(model.shape) - 1))
    density, flow, polar_diagonal, polar_edge = blank(), blank(), blank(), bands()
    current = ntuple(_ -> blank(), Val(3))
    current_rate = ntuple(_ -> blank(), Val(3))
    frictional = _qni_frictional(model)
    moments = if frictional
        map(model.collision_rates) do rate
            _qni_collision_active(rate) || return nothing
            (
                density = blank(),
                current = ntuple(_ -> blank(), Val(3)),
                diagonal = blank(),
                edge = bands(),
            )
        end
    else
        nothing
    end
    edge_magnetic = map(a -> map(Q, a), magnetic)
    function centered_magnetic(a)
        return [(a[_cold_previous(i, count)] + a[i]) / 2 for i in eachindex(a)]
    end
    centered = map(centered_magnetic, edge_magnetic)
    _qni_ion_moments!(
        density,
        current,
        flow,
        current_rate,
        polar_diagonal,
        polar_edge,
        species,
        centered,
        Bx,
        dx,
        model.shape;
        partial = moments,
    )
    floor = Q(model.nfloor)
    all(n -> n > 0 && n >= floor, density) || throw(
        ArgumentError("quasineutral inertia requires positive physical ion density at every node"),
    )
    conductivity = model.electron_conductivity
    if conductivity isa Real && _qni_conducting(model) && heat_dt !== nothing
        2 * heat_dt * Q(conductivity) * (Q(model.adiabatic_index) - 1) < dx^2 * minimum(density) ||
            throw(
                ArgumentError(
                    "quasineutral conduction requires 2*dt*electron_conductivity*(γ-1) < dx^2*min(density) at each stage",
                ),
            )
    end
    Jy = [-(edge_magnetic[2][i] - edge_magnetic[2][_cold_previous(i, count)]) / dx for i = 1:count]
    Jz = [(edge_magnetic[1][i] - edge_magnetic[1][_cold_previous(i, count)]) / dx for i = 1:count]
    electron = (
        map(/, current[1], density),
        map((I, J, n) -> (I - J) / n, current[2], Jy, density),
        map((I, J, n) -> (I - J) / n, current[3], Jz, density),
    )

    # The electron mass flux is the instantaneous derivative of the same spline
    # charge. Its centered momentum flux closes the kinetic-energy pairing.
    momentum_flux = map(electron) do u
        [flow[i] * (u[i] + u[_cold_next(i, count)]) / 2 for i = 1:count]
    end
    pressure = if internal === nothing
        blank()
    else
        closure = Q(model.adiabatic_index) - 1
        map(e -> closure * Q(e), internal)
    end
    loads = ntuple(_ -> blank(), Val(3))
    center_divisor = 2 * dx
    for i = 1:count
        left, right = _cold_previous(i, count), _cold_next(i, count)
        u = map(a -> a[i], electron)
        B = (Bx, centered[1][i], centered[2][i])
        Lorentz = _qni_cross(u, B)
        for c = 1:3
            advection = (momentum_flux[c][i] - momentum_flux[c][left]) / dx
            loads[c][i] = -density[i] * Lorentz[c] - mass * (current_rate[c][i] + advection)
        end
        loads[1][i] -= (pressure[right] - pressure[left]) / center_divisor
    end
    # Friction enters the electron momentum row directly and through the
    # differentiated ion current. Neither term depends on E.
    friction =
        frictional ? _qni_friction(model.collision_rates, moments, electron, mass, Bx, centered) :
        nothing
    if friction !== nothing
        for c = 1:3, i = 1:count
            loads[c][i] += friction.force[c][i] - mass * friction.current_rate[c][i]
        end
    end

    core = map((n, response) -> n + mass * response, density, polar_diagonal)
    edge = map(band -> map(a -> mass * a, band), polar_edge)
    poisson = mass / dx^2
    transverse_diag = map(x -> x + 2 * poisson, core)
    transverse_edge = (map(x -> x - poisson, first(edge)), Base.tail(edge)...)
    Ex = only(_qni_cyclic_solve(core, edge, (loads[1],)))
    Ey, Ez = _qni_cyclic_solve(transverse_diag, transverse_edge, (loads[2], loads[3]))
    E = (Ex, Ey, Ez)
    for (c, component) in enumerate(E)
        diag, bands = c == 1 ? (core, edge) : (transverse_diag, transverse_edge)
        for i = 1:count
            _qni_response(diag, bands, component, i) == loads[c][i] ||
                error("exact quasineutral electric solve did not close its original row")
        end
    end
    fields = (; density, electric = E, electron_velocity = electron, dx)
    rates || return fields
    dB = (
        [(Ez[_cold_next(i, count)] - Ez[i]) / dx for i = 1:count],
        [-(Ey[_cold_next(i, count)] - Ey[i]) / dx for i = 1:count],
    )
    de = if internal === nothing
        nothing
    else
        specific = map((e, n) -> Q(e) / n, internal, density)
        face_flux =
            [flow[i] * (specific[i] + specific[_cold_next(i, count)]) / 2 for i = 1:count]
        ux = electron[1]
        transport = [
            -(face_flux[i] - face_flux[_cold_previous(i, count)]) / dx -
            pressure[i] * (ux[_cold_next(i, count)] - ux[_cold_previous(i, count)]) /
            center_divisor for i = 1:count
        ]
        if friction !== nothing
            for i in eachindex(transport)
                transport[i] += friction.heating[i]
            end
        end
        transport
    end
    conduction = if !_qni_conducting(model)
        nothing
    else
        other_internal_rate = dx * sum(de)
        heat = _qni_conductive_heat!(
            de,
            pressure,
            density,
            model,
            edge_magnetic,
            dx,
            heat_dt,
            balance,
        )
        merge(heat, (; other_internal_rate))
    end
    joule = friction === nothing ? zero(_QuasineutralQ) : dx * sum(friction.heating)
    ion = _qni_ion_rates(species, E, centered, Bx, dx, friction, model.shape)
    stage_rates = merge(fields, (; ion, magnetic = dB, internal = de, friction, joule, conduction))
    tensor_drag = _qni_tensor_drag(model)
    if balance || tensor_drag
        work = _qni_friction_work(species, stage_rates; momentum = tensor_drag)
        stage_rates = merge(stage_rates, work)
    end
    balance || return stage_rates
    energy_rate = _qni_energy_rate(
        species,
        edge_magnetic,
        flow,
        current_rate,
        polar_diagonal,
        polar_edge,
        stage_rates,
        mass,
    )
    return merge(stage_rates, (; energy_rate))
end

function _qni_energy_rate(species, magnetic, flow, current_rate, diagonal, edge, fields, mass)
    Q = _exact_rational
    dx, E = fields.dx, fields.electric
    ion_rate = zero(_QuasineutralQ)
    for (ps, rate) in zip(species, fields.ion)
        ion_mass = Q(ps.m)
        for p in eachindex(ps.weight)
            _, acceleration... = _qni_marker_rates(_ExactNumber(), rate, p)
            product = sum(c -> Q(ps.v[c][p]) * acceleration[c], 1:3)
            ion_rate += ion_mass * Q(ps.weight[p]) * product
        end
    end
    count = length(flow)
    dB = fields.magnetic
    friction = fields.friction
    electron_rate = magnetic_rate = zero(_QuasineutralQ)
    for i in eachindex(flow)
        left = _cold_previous(i, count)
        density_rate = (flow[left] - flow[i]) / dx
        curl_rate =
            (zero(_QuasineutralQ), (dB[2][left] - dB[2][i]) / dx, (dB[1][i] - dB[1][left]) / dx)
        u = map(a -> a[i], fields.electron_velocity)
        momentum_rate = ntuple(Val(3)) do c
            response = _qni_response(diagonal, edge, E[c], i)
            total = current_rate[c][i] + response - curl_rate[c]
            friction === nothing ? total : total + friction.current_rate[c][i]
        end
        electron_rate += sum(c -> u[c] * momentum_rate[c], 1:3) - density_rate * sum(abs2, u) / 2
        magnetic_rate += magnetic[1][i] * dB[1][i] + magnetic[2][i] * dB[2][i]
    end
    internal_rate = fields.internal === nothing ? zero(_QuasineutralQ) : dx * sum(fields.internal)
    rate = (
        ion = ion_rate,
        electron_bulk = dx * mass * electron_rate,
        magnetic = dx * magnetic_rate,
        internal = internal_rate,
    )
    iszero(sum(rate)) || error("exact quasineutral semidiscrete energy rate is unbalanced")
    return rate
end

# Evaluate each partner independently using the actual recoil and electron
# force, including the momentum pairing when a tensor is active.
function _qni_friction_work(species, fields; momentum)
    Q = _exact_rational
    dx, friction = fields.dx, fields.friction
    ion_work = electron_work = zero(_QuasineutralQ)
    ion_force = ntuple(_ -> zero(_QuasineutralQ), Val(3))
    if friction !== nothing
        for (ps, ion) in zip(species, fields.ion)
            ion.drag === nothing && continue
            ion_mass = Q(ps.m)
            for p in eachindex(ps.weight)
                drag = _qni_marker_drag(ion, p)
                product = sum(c -> Q(ps.v[c][p]) * drag[c], 1:3)
                marker_mass = ion_mass * Q(ps.weight[p])
                ion_work += marker_mass * product
                if momentum
                    impulse_rate = map(component -> marker_mass * component, drag)
                    ion_force = map(+, ion_force, impulse_rate)
                end
            end
        end
        for i in eachindex(fields.density)
            electron_work += sum(c -> fields.electron_velocity[c][i] * friction.force[c][i], 1:3)
        end
        electron_work *= dx
    end
    work = (; electron_work, ion_work, joule = fields.joule)
    iszero(electron_work + ion_work + work.joule) ||
        error("exact quasineutral friction work and Joule heating are unbalanced")
    if momentum
        friction === nothing && error("tensor drag requires a friction stage")
        ion_force == map(component -> -dx * sum(component), friction.force) ||
            error("exact quasineutral tensor drag and marker recoil do not balance momentum")
    end
    return (friction_work = work, drag_ion_force = momentum ? ion_force : nothing)
end
