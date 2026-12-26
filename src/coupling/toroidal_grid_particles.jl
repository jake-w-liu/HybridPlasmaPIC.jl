# Cartesian trajectories can pass through the magnetic axis without an
# angular velocity or a change of chart. The interpolation towards that
# axis is a convex combination with the entire first ring.
struct _TGShape{T}
    radial::Int
    theta::Int
    phi::Int
    dr::T
    dt::T
    dp::T
    ring::T
end

function _tg_angle(y, x, spacing, count)
    u = atan(y, x) / spacing
    j = floor(Int, u)
    return mod(j, count) + 1, u - j
end

# The rounded cylindrical radius can put an exterior point inside, even
# when dr is exact. Enclose both the point and the RK travel distance.
@inline function _tg_norm_squared(v)
    return _enclosed_square(_enclose(v[1])) +
           _enclosed_square(_enclose(v[2])) +
           _enclosed_square(_enclose(v[3]))
end

function _tg_inside(g::ToroidalGrid{T}, x, h = zero(T), velocities = ()) where {T}
    wall = length(g.r) * g.dr
    major = _enclosed_root(_enclosed_square(_enclose(x[1])) + _enclosed_square(_enclose(x[2])))
    radius =
        _enclosed_root(_enclosed_square(major - _enclose(g.R0)) + _enclosed_square(_enclose(x[3])))
    if !isempty(velocities)
        speed2 = _enclose(0.0)
        for v in velocities
            value = _tg_norm_squared(v)
            speed2 = _Enclosure(max(speed2.lower, value.lower), max(speed2.upper, value.upper))
        end
        radius += _enclose(h) * _enclosed_root(speed2)
    end
    radius.upper < wall && return true
    radius.lower >= wall && return false
    return _tg_inside_exact(g.R0, wall, x, h, velocities)
end

# Test sqrt((sqrt(S)-R)^2 + z^2) < a - sqrt(travel2) without rounding
# either root. After the first square this is d + sqrt(L) < sqrt(U).
# Move the constant to the positive side before squaring again.
@noinline function _tg_inside_exact(major, wall, point, h, velocities)
    x, y, z = _exact_rational.(point)
    R, a = _exact_rational(major), _exact_rational(wall)
    speed2 = zero(R)
    for v in velocities
        speed2 = max(speed2, sum(u -> _exact_rational(u)^2, v))
    end
    travel2 = _exact_rational(h)^2 * speed2
    travel2 < a^2 || return false
    S = x^2 + y^2
    d = S + R^2 + z^2 - a^2 - travel2
    L, U = 4a^2 * travel2, 4R^2 * S
    if d >= 0
        rest = U - L - d^2
        return rest > 0 && rest^2 > 4d^2 * L
    end
    rest = L - U - d^2
    return rest < 0 || rest^2 < 4d^2 * U
end

function _tg_shape(g::ToroidalGrid{T}, x) where {T}
    n, m, l = gridsize(g)
    _tg_inside(g, x) || throw(ArgumentError("toroidal ion reaches or leaves its outer wall"))
    major = hypot(x[1], x[2]) - g.R0
    r = hypot(major, x[3])
    j, dt = iszero(r) ? (1, zero(T)) : _tg_angle(x[3], major, g.dθ, m)
    k, dp = _tg_angle(x[2], x[1], g.dφ, l)
    radial = r / g.dr
    u = clamp(radial - T(0.5), zero(T), T(n - 1))
    i = min(floor(Int, u), n - 2)
    return _TGShape(i + 1, j, k, u - i, dt, dp, max(zero(T), one(T) - 2radial))
end

# The exact same weights enter deposition and interpolation. Reducing a
# value instead of accumulating into a captured variable avoids boxed sums.
@inline function _tg_reduce(f::F, result, g, s) where {F}
    _, m, l = gridsize(g)
    i, j, k = s.radial, s.theta, s.phi
    for (b, wb) in ((k, 1 - s.dp), (_tg_next(k, l), s.dp))
        iszero(wb) && continue
        if s.ring > 0
            w = wb * s.ring / m
            for a = 1:m
                result = f(result, CartesianIndex(1, a, b), w)
            end
        end
        for (a, wa) in ((j, 1 - s.dt), (_tg_next(j, m), s.dt))
            w = (1 - s.ring) * wb * wa
            result = f(result, CartesianIndex(i, a, b), w * (1 - s.dr))
            result = f(result, CartesianIndex(i + 1, a, b), w * s.dr)
        end
    end
    return result
end

# A charge share can underflow before division by a small volume, and
# opposing currents can overflow before they meet. Replay the affected
# deposition from the represented shape coefficients and original factors.
@noinline function _tg_exact_moments!(
    density,
    current,
    recover,
    g,
    metrics,
    config,
    shapes,
    velocity,
)
    T = eltype(density)
    cells = Dict{CartesianIndex{3},Tuple{_ExactProductSum,NTuple{3,_ExactTripleSum}}}()
    for p in eachindex(shapes)
        weight = config.weight[p]
        iszero(weight) && continue
        _tg_reduce(nothing, g, shapes[p]) do _, cell, fraction
            (iszero(fraction) || !recover[cell]) && return nothing
            amount, fluxes = get!(cells, cell) do
                (_ExactProductSum(), ntuple(_ -> _ExactTripleSum(), 3))
            end
            _add_product!(amount, weight, fraction)
            for d = 1:3
                _add_product!(fluxes[d], weight, fraction, velocity[p][d])
            end
            nothing
        end
    end
    for (cell, (amount, fluxes)) in cells
        factor = _exact_rational(config.q) / _exact_rational(metrics.volume[cell[1], cell[2]])
        density[cell] = _from_exact(T, factor * _exact_rational(amount))
        iszero(density[cell]) && throw(ArgumentError("toroidal charge density vanished"))
        current[cell] = ntuple(d -> _from_exact(T, factor * _exact_rational(fluxes[d])), 3)
    end
    return nothing
end

function _tg_moments(g::ToroidalGrid{T}, metrics, config, shapes, velocity) where {T}
    density = zeros(T, gridsize(g))
    current = fill(_tg_zero(T), gridsize(g))
    # Recover each affected cell from all its contributors. One subnormal
    # marker leaves the rest of the mesh on the ordinary path.
    recover = falses(gridsize(g))
    for p in eachindex(shapes)
        charge = config.q * config.weight[p]
        v = velocity[p]
        normal = _kinetic_normal_product(config.q, config.weight[p], charge)
        _tg_reduce(nothing, g, shapes[p]) do _, cell, fraction
            iszero(fraction) && return nothing
            dq = charge * fraction
            dj = dq .* v
            density[cell] += dq
            current[cell] = current[cell] .+ dj
            ok =
                normal &
                _kinetic_normal_product(charge, fraction, dq) &
                _kinetic_normal_product(dq, v[1], dj[1]) &
                _kinetic_normal_product(dq, v[2], dj[2]) &
                _kinetic_normal_product(dq, v[3], dj[3]) &
                isfinite(density[cell]) &
                all(isfinite, current[cell])
            ok || (recover[cell] = true)
            nothing
        end
    end
    if any(recover)
        _tg_exact_moments!(density, current, recover, g, metrics, config, shapes, velocity)
    end
    for cell in CartesianIndices(density)
        if !recover[cell]
            volume = metrics.volume[cell[1], cell[2]]
            q = density[cell]
            density[cell] = q / volume
            iszero(density[cell]) &&
                !iszero(q) &&
                throw(ArgumentError("toroidal charge density vanished"))
            current[cell] = current[cell] ./ volume
        end
        rho = density[cell] + config.background_charge_density
        isfinite(rho) && rho > 0 && all(isfinite, current[cell]) ||
            throw(ArgumentError("toroidal Hall law requires positive density and finite current"))
    end
    return density, current
end

function _tg_gather(g::ToroidalGrid{T}, field, shape) where {T}
    return _tg_reduce(_tg_zero(T), g, shape) do value, cell, fraction
        value .+ fraction .* field[cell]
    end
end
