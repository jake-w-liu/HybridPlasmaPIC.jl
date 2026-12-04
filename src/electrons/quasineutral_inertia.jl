const _QuasineutralQ = Rational{BigInt}
const _QuasineutralEnergy = @NamedTuple{
    ion::_QuasineutralQ,
    electron_bulk::_QuasineutralQ,
    magnetic::_QuasineutralQ,
    internal::_QuasineutralQ,
}

@inline _qni_cross(a, b) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

function _qni_cic(x, vx, dx, count)
    coordinate = x / dx
    cell = fld(numerator(coordinate), denominator(coordinate))
    fraction = coordinate - cell
    left = Int(cell) + 1
    # At a knot the instantaneous derivative follows the actual flight.
    if iszero(fraction) && vx < 0
        left = _cold_previous(left, count)
        fraction = one(_QuasineutralQ)
    end
    return left, _cold_next(left, count), 1 - fraction, fraction
end

@inline function _qni_marker_sample(ps, p, magnetic, Bx, dx, count)
    Q = _exact_rational
    velocity = ntuple(c -> Q(ps.v[c][p]), Val(3))
    i, j, a, b = _qni_cic(Q(ps.x[1][p]), velocity[1], dx, count)
    B = (Bx, a * magnetic[1][i] + b * magnetic[1][j], a * magnetic[2][i] + b * magnetic[2][j])
    return i, j, a, b, velocity, _qni_cross(velocity, B)
end

function _qni_cyclic_solve(diagonal, edge, loads)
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
)
    Q = _exact_rational
    count = length(density)
    inv_dx = inv(dx)
    for ps in species
        q, ratio = Q(ps.q), Q(ps.q) / Q(ps.m)
        for p in eachindex(ps.weight)
            weight = Q(ps.weight[p])
            iszero(weight) && continue
            i, j, a, b, v, magnetic_acceleration =
                _qni_marker_sample(ps, p, magnetic, Bx, dx, count)
            charge = q * weight * inv_dx
            force = charge * ratio
            density[i] += charge * a
            density[j] += charge * b
            crossing = charge * v[1]
            flow[i] += crossing
            diagonal[i] += force * a^2
            diagonal[j] += force * b^2
            edge[i] += force * a * b
            crossing_rate = crossing * inv_dx
            for c = 1:3
                current[c][i] += charge * a * v[c]
                current[c][j] += charge * b * v[c]
                rotation = force * magnetic_acceleration[c]
                crossing_momentum = crossing_rate * v[c]
                current_rate[c][i] += a * rotation - crossing_momentum
                current_rate[c][j] += b * rotation + crossing_momentum
            end
        end
    end
    return nothing
end

function _qni_ion_rates(species, E, magnetic, Bx, dx)
    Q = _exact_rational
    count = length(E[1])
    return map(species) do ps
        ratio = Q(ps.q) / Q(ps.m)
        position = Vector{_QuasineutralQ}(undef, length(ps.weight))
        acceleration = ntuple(_ -> similar(position), Val(3))
        for p in eachindex(ps.weight)
            i, j, a, b, v, rotation = _qni_marker_sample(ps, p, magnetic, Bx, dx, count)
            position[p] = v[1]
            for c = 1:3
                acceleration[c][p] = ratio * (a * E[c][i] + b * E[c][j] + rotation[c])
            end
        end
        (; position, acceleration)
    end
end

function _qni_stage(model, species, magnetic, internal; rates, balance = false)
    Q = _exact_rational
    mass, Bx = Q(model.electron_mass), Q(model.guide_field)
    count = only(model.g.n)
    dx = Q(only(model.g.L)) / count
    blank() = zeros(_QuasineutralQ, count)
    density, flow, polar_diagonal, polar_edge = blank(), blank(), blank(), blank()
    current = ntuple(_ -> blank(), Val(3))
    current_rate = ntuple(_ -> blank(), Val(3))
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
    )
    floor = Q(model.nfloor)
    all(n -> n > 0 && n >= floor, density) || throw(
        ArgumentError("quasineutral inertia requires positive physical ion density at every node"),
    )
    Jy = [-(edge_magnetic[2][i] - edge_magnetic[2][_cold_previous(i, count)]) / dx for i = 1:count]
    Jz = [(edge_magnetic[1][i] - edge_magnetic[1][_cold_previous(i, count)]) / dx for i = 1:count]
    electron = (
        map(/, current[1], density),
        map((I, J, n) -> (I - J) / n, current[2], Jy, density),
        map((I, J, n) -> (I - J) / n, current[3], Jz, density),
    )

    # The electron mass flux is the instantaneous derivative of the same CIC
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

    core = map((n, response) -> n + mass * response, density, polar_diagonal)
    edge = map(a -> mass * a, polar_edge)
    poisson = mass / dx^2
    transverse_diag = map(x -> x + 2 * poisson, core)
    transverse_edge = map(x -> x - poisson, edge)
    Ex = only(_qni_cyclic_solve(core, edge, (loads[1],)))
    Ey, Ez = _qni_cyclic_solve(transverse_diag, transverse_edge, (loads[2], loads[3]))
    E = (Ex, Ey, Ez)
    for (c, component) in enumerate(E)
        diag, band = c == 1 ? (core, edge) : (transverse_diag, transverse_edge)
        for i = 1:count
            left, right = _cold_previous(i, count), _cold_next(i, count)
            diag[i] * component[i] + band[left] * component[left] + band[i] * component[right] ==
            loads[c][i] || error("exact quasineutral electric solve did not close its original row")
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
        [
            -(face_flux[i] - face_flux[_cold_previous(i, count)]) / dx -
            pressure[i] * (ux[_cold_next(i, count)] - ux[_cold_previous(i, count)]) /
            center_divisor for i = 1:count
        ]
    end
    ion = _qni_ion_rates(species, E, centered, Bx, dx)
    stage_rates = merge(fields, (; ion, magnetic = dB, internal = de))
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
            product = sum(c -> Q(ps.v[c][p]) * rate.acceleration[c][p], 1:3)
            ion_rate += ion_mass * Q(ps.weight[p]) * product
        end
    end
    count = length(flow)
    dB = fields.magnetic
    electron_rate = magnetic_rate = zero(_QuasineutralQ)
    for i in eachindex(flow)
        left, right = _cold_previous(i, count), _cold_next(i, count)
        density_rate = (flow[left] - flow[i]) / dx
        curl_rate =
            (zero(_QuasineutralQ), (dB[2][left] - dB[2][i]) / dx, (dB[1][i] - dB[1][left]) / dx)
        u = map(a -> a[i], fields.electron_velocity)
        momentum_rate = ntuple(Val(3)) do c
            response = diagonal[i] * E[c][i] + edge[left] * E[c][left] + edge[i] * E[c][right]
            current_rate[c][i] + response - curl_rate[c]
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
