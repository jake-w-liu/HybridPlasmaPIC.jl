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

# The ordinary linear cloud gives a uniform physical population 13/12
# of the true charge on the first ring. Match the mass on the two sides
# of each face, first in θ at fixed r, then in r for each receiving θ
# cell. See docs/TOROIDAL_GRID_HYBRID.md for the integral identities.
function _tg_weights(g::ToroidalGrid{T}, rounded_axis = false) where {T}
    n, m, _ = gridsize(g)
    radial = Matrix{NTuple{2,T}}(undef, n - 1, m)
    offset = [cld(m, 4b) for b = 1:n-1]
    fan = Vector{T}(undef, m)
    polar = Vector{NTuple{2,Float64}}(undef, m)
    # Evaluate the geometric coefficients in Float64 even for a Float32
    # mesh. On a thin central hole the angular denominator can be small.
    x = π / m
    mean = sin(x) / x
    alpha = (sin(x / 2) / (x / 2))^2
    beta = x < 1e-3 ? x * (1 / 6 - x^2 / 120) : (1 - mean) / x
    for j = 1:m
        s, c = sincos((2j - 1) * x)
        polar[j] = (-s * beta, c * alpha)
        eta = Float64(g.dr) / g.R0 * mean * cos(2(j - 1) * x)
        fan[j] = eta / 2
        for b = 1:n-1
            # The outward correction would shift a linear Cartesian
            # field by O(dr) near the axis. Move a share of the outer
            # weight symmetrically in angle to cancel this first moment.
            center = b + 1 / (20b)
            scale = 4b * (1 + center * eta)
            gap = 2sinpi(offset[b] / m)^2
            shift = (1 + 2b * eta) / scale
            share = (1 - center * Float64(g.dr) / g.R0 * mean) / (scale * (b + 0.5) * gap)
            radial[b, j] = (T(shift), T(share))
        end
    end
    return (; radial, fan, polar, offset, rounded_axis)
end

# The rounded cylindrical radius can equal R0 for a point several radial
# cells from the axis. Rationalize the difference, keeping the square
# residuals until after cancellation. Only the denominator needs a root.
@inline function _tg_major_offset(R0::T, x, y) where {T}
    iszero(y) && return abs(x) - R0
    iszero(x) && return abs(y) - R0
    a, b, r = Float64(x), Float64(y), Float64(R0)
    if all(_dd_factor, (a, b, r))
        xx, ex = _eft_two_product(a, a)
        yy, ey = _eft_two_product(b, b)
        rr, er = _eft_two_product(r, r)
        numerator = _eft_sum_dd((xx, yy, -rr, ex, ey, -er))
        return T(numerator[1] / (hypot(a, b) + r))
    end
    Q = _exact_rational
    major2 = Q(x)^2 + Q(y)^2
    root = _scaled_positive_rational_root(Float64, major2, RoundNearest)
    return _from_exact(T, (major2 - Q(R0)^2) / (root + Q(R0)))
end

function _tg_shape(g::ToroidalGrid{T}, x, weights = _tg_weights(g)) where {T}
    n, m, l = gridsize(g)
    _tg_inside(g, x) || throw(ArgumentError("toroidal ion reaches or leaves its outer wall"))
    major = if isnothing(weights) || weights.rounded_axis
        hypot(x[1], x[2]) - g.R0
    else
        _tg_major_offset(g.R0, x[1], x[2])
    end
    r = hypot(major, x[3])
    j, dt = iszero(r) ? (1, zero(T)) : _tg_angle(x[3], major, g.dθ, m)
    if !isnothing(weights)
        # Piecewise linear between 0, the weighted face value and 1.
        a, b = weights.polar[j]
        ratio = Float64(r) / g.R0
        dt += 2min(dt, 1 - dt) * T(a * ratio / (1 + b * ratio))
    end
    k, dp = _tg_angle(x[2], x[1], g.dφ, l)
    radial = r / g.dr
    u = clamp(radial - T(0.5), zero(T), T(n - 1))
    i = min(floor(Int, u), n - 2)
    return _TGShape(i + 1, j, k, u - i, dt, dp, max(zero(T), one(T) - 2radial))
end

# The exact same weights enter deposition and interpolation. Reducing a
# value instead of accumulating into a captured variable avoids boxed sums.
@inline function _tg_reduce(f::F, result, g, s, weights) where {F}
    _, m, l = gridsize(g)
    i, j, k = s.radial, s.theta, s.phi
    jp = _tg_next(j, m)
    first = second = s.dr
    left = right = zero(s.dr)
    offset = 0
    # Schemas 1 and 2 replay the original linear cloud.
    if !isnothing(weights)
        factor = s.dr * (1 - s.dr)
        a, b = weights.radial[i, j]
        c, d = weights.radial[i, jp]
        first += factor * a
        second += factor * c
        left, right = factor * b, factor * d
        offset = weights.offset[i]
    end
    for (b, wb) in ((k, 1 - s.dp), (_tg_next(k, l), s.dp))
        iszero(wb) && continue
        if s.ring > 0
            w = wb * s.ring / m
            for a = 1:m
                # In the first half-cell the ring has the angular mass
                # fractions at the ion radius, uniform at the axis.
                share = isnothing(weights) ? w : w * (1 + (1 - s.ring) * weights.fan[a])
                result = f(result, CartesianIndex(1, a, b), share)
            end
        end
        for (a, wa, outer, share) in ((j, 1 - s.dt, first, left), (jp, s.dt, second, right))
            w = (1 - s.ring) * wb * wa
            result = f(result, CartesianIndex(i, a, b), w * (1 - outer))
            result = f(result, CartesianIndex(i + 1, a, b), w * (outer - share))
            if !iszero(share)
                minus = a > offset ? a - offset : a - offset + m
                plus = a + offset > m ? a + offset - m : a + offset
                half = w * (share / 2)
                result = f(result, CartesianIndex(i + 1, minus, b), half)
                result = f(result, CartesianIndex(i + 1, plus, b), half)
            end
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
    weights,
)
    T = eltype(density)
    cells = Dict{CartesianIndex{3},Tuple{_ExactProductSum,NTuple{3,_ExactTripleSum}}}()
    for p in eachindex(shapes)
        weight = config.weight[p]
        iszero(weight) && continue
        _tg_reduce(nothing, g, shapes[p], weights) do _, cell, fraction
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

# For positive dq, rounding is monotone in the magnitude of each finite
# velocity component. One product with the smallest nonzero factor checks
# the lower limit for dq and all nonzero components of dq*v at once.
@inline function _tg_least_factor(v::NTuple{3,T}) where {T}
    factor = one(T)
    for x in v
        factor = min(factor, ifelse(iszero(x), one(T), abs(x)))
    end
    return factor
end

function _tg_moments(g::ToroidalGrid{T}, metrics, config, shapes, velocity, weights) where {T}
    density = zeros(T, gridsize(g))
    current = fill(_tg_zero(T), gridsize(g))
    # Recover each affected cell from all its contributors. One subnormal
    # marker leaves the rest of the mesh on the ordinary path.
    recover = falses(gridsize(g))
    for p in eachindex(shapes)
        weight = config.weight[p]
        iszero(weight) && continue
        charge = config.q * weight
        v = velocity[p]
        least = _tg_least_factor(v)
        normal = _kinetic_normal_product(config.q, weight, charge)
        _tg_reduce(nothing, g, shapes[p], weights) do _, cell, fraction
            iszero(fraction) && return nothing
            dq = charge * fraction
            dj = dq .* v
            density[cell] += dq
            current[cell] = current[cell] .+ dj
            normal & (dq * least >= 2floatmin(T)) || (recover[cell] = true)
            nothing
        end
    end
    # A nonfinite partial sum stays nonfinite through all additions.
    for cell in eachindex(density)
        isfinite(density[cell]) & all(isfinite, current[cell]) || (recover[cell] = true)
    end
    if any(recover)
        _tg_exact_moments!(density, current, recover, g, metrics, config, shapes, velocity, weights)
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

function _tg_gather(g::ToroidalGrid{T}, field, shape, weights = _tg_weights(g)) where {T}
    return _tg_reduce(_tg_zero(T), g, shape, weights) do value, cell, fraction
        value .+ fraction .* field[cell]
    end
end
