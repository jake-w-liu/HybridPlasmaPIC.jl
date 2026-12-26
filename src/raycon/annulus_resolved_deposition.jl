# A ray stores cumulative species absorption at nonuniform sigma samples.
# Fit its derivative on one chord in units of that chord's secant. A
# repeated conversion time separates two independent interpolants.
function _tah_ray_slopes(sigma, dep, species, k, change)
    Q = _exact_rational
    h = Q(sigma[k]) - Q(sigma[k-1])
    function neighbor(j)
        1 <= j < length(sigma) && sigma[j] < sigma[j+1] || return nothing
        span = Q(sigma[j+1]) - Q(sigma[j])
        gain = Q(dep[species, j+1]) - Q(dep[species, j])
        gain >= 0 || throw(ArgumentError("Raycon heating requires nondecreasing absorption"))
        # The derivative at the common node of the quadratic through
        # three successive samples, divided by change/h.
        return (span + h^2 * gain / (change * span)) / (span + h)
    end
    left, right = neighbor(k - 2), neighbor(k)
    if left === nothing
        right === nothing && return (change, change)
        left = max(zero(_CompositeQ), 2 - right)
    elseif right === nothing
        right = max(zero(_CompositeQ), 2 - left)
    end
    # The derivative in quadratic Bernstein form has ordinates
    # (left, 3-left-right, right). Scale both endpoints together to
    # keep every ordinate nonnegative. Restore physical units before
    # rounding so a dyadic endpoint rate survives even when the ratio
    # to its secant is not dyadic. The ledgers avoid denominators from
    # the adaptive steps.
    scale = max(one(_CompositeQ), (left + right) / 3)
    return _round_significant(change * left / scale, 96; down = true),
    _round_significant(change * right / scale, 96; down = true)
end

function _tah_ray_cut!(cuts, t, bits)
    cut = _round_significant(t, bits)
    0 < cut < 1 || throw(ArgumentError("Raycon chord crossing is unresolved at an endpoint"))
    push!(cuts, cut)
    return cut
end

# In the (R-R0,Z/kappa) plane a ring gives a*t^2 + 2b*t + c = 0.
# Count interior roots from the original signs. Form the root away
# from cancellation first and use the product of the roots for the other.
function _tah_ray_ring_cuts!(cuts, a, b, c, bits)
    disc = b^2 - a * c
    disc < 0 && return
    if iszero(disc)
        -a < b < 0 && _tah_ray_cut!(cuts, -b / a, bits)
        return
    end
    finish = a + 2b + c
    first = c > 0 && b < 0 && (finish < 0 || a + b > 0)
    last = finish > 0 && a + b > 0 && (c < 0 || b < 0)
    first || last || return
    root = _rational_sqrt(disc, bits + 32)
    q = b < 0 ? root - b : -root - b
    lo, hi = minmax(q / a, c / q)
    if first
        lo = _tah_ray_cut!(cuts, lo, bits)
    end
    if last
        hi = _tah_ray_cut!(cuts, hi, bits)
    end
    first &&
        last &&
        lo >= hi &&
        throw(ArgumentError("Raycon chord cannot resolve two ring crossings"))
    return
end

function _tah_ray_cuts(mesh, R, Z, dR, dZ)
    Q = _exact_rational
    x, z = R - Q(mesh.R0), Z / Q(mesh.elongation)
    u, v = dR, dZ / Q(mesh.elongation)
    a, b = u^2 + v^2, x * u + z * v
    start, finish = x^2 + z^2, (x + u)^2 + (z + v)^2
    low = -a < b < 0 ? start - b^2 / a : min(start, finish)
    high = max(start, finish)
    cuts = _CompositeQ[0, 1]
    # Along a very long chord a fixed number of bits in t can collapse
    # both walls onto one cut. The speed bounds |dr/dt| and eps(inner)
    # bounds the represented ring separation from below.
    span = (abs(u) + abs(v)) / Q(eps(mesh.r_inner))
    bits = max(96, 40 + ndigits(numerator(span); base = 2) - ndigits(denominator(span); base = 2))
    # The radii are sorted and represented in mesh precision. Rounding
    # the search bounds to it can only add candidates for exact testing.
    T = eltype(mesh.r)
    begin_at = searchsortedfirst(mesh.r, _sqrt_from_exact(T, low))
    end_at = searchsortedlast(mesh.r, _sqrt_from_exact(T, high))
    for j = begin_at:end_at
        _tah_ray_ring_cuts!(cuts, a, b, start - Q(mesh.r[j])^2, bits)
    end
    # Intersect oriented radial half-lines, including the periodic seam.
    for j in eachindex(mesh.su)
        sn, cs = Q(mesh.su[j]), Q(mesh.cu[j])
        opening = x * sn - z * cs
        drift = u * sn - v * cs
        opening * (opening + drift) < 0 || continue
        t = -opening / drift
        (x + t * u) * cs + (z + t * v) * sn > 0 && _tah_ray_cut!(cuts, t, bits)
    end
    sort!(cuts)
    return cuts
end

function _tah_ray_resolved!(power, mesh, sigma, y, dep, species, k, change)
    Q = _exact_rational
    R, Z = Q(y[1, k-1]), Q(y[2, k-1])
    dR, dZ = Q(y[1, k]) - R, Q(y[2, k]) - Z
    if iszero(dR) && iszero(dZ)
        return _tah_ray_midpoint!(power, mesh, R, Z, change) ? change : zero(_CompositeQ)
    end
    cuts = _tah_ray_cuts(mesh, R, Z, dR, dZ)
    left, right = _tah_ray_slopes(sigma, dep, species, k, change)
    middle = 3change - left - right
    mapped = zero(_CompositeQ)
    for j = 2:length(cuts)
        width = cuts[j] - cuts[j-1]
        iszero(width) && continue
        # This positive open rule integrates cubics exactly. Thus the
        # weights integrate the quadratic absorption rate exactly on
        # each piece and never place a finite sample on a wall cut.
        for (offset, weight) in ((1, 13), (3, 11), (5, 11), (7, 13))
            t = cuts[j-1] + offset * width / 8
            rate = left * (1 - t)^2 + 2middle * t * (1 - t) + right * t^2
            amount = width * rate * weight / 48
            _tah_ray_midpoint!(power, mesh, R + t * dR, Z + t * dZ, amount) && (mapped += amount)
        end
    end
    0 <= mapped <= change || error("resolved Raycon absorption left its segment budget")
    return mapped
end
