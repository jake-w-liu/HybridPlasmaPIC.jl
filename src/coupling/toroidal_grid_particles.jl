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

_tg_radius(g, x) = hypot(hypot(x[1], x[2]) - g.R0, x[3])

function _tg_shape(g::ToroidalGrid{T}, x) where {T}
    n, m, l = gridsize(g)
    major = hypot(x[1], x[2]) - g.R0
    r = hypot(major, x[3])
    r < n * g.dr || throw(ArgumentError("toroidal ion reaches or leaves its outer wall"))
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

function _tg_moments(g::ToroidalGrid{T}, metrics, config, shapes, velocity) where {T}
    density = zeros(T, gridsize(g))
    current = fill(_tg_zero(T), gridsize(g))
    for p in eachindex(shapes)
        charge = config.q * config.weight[p]
        v = velocity[p]
        _tg_reduce(nothing, g, shapes[p]) do _, cell, fraction
            dq = charge * fraction
            density[cell] += dq
            current[cell] = current[cell] .+ dq .* v
            nothing
        end
    end
    for cell in CartesianIndices(density)
        volume = metrics.volume[cell[1], cell[2]]
        density[cell] /= volume
        current[cell] = current[cell] ./ volume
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
