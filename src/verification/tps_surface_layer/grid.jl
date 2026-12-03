# Explicit mesh inputs of characteristic_solver.py (SVC smooth_boundary). Generate
# breakpoints and quadrature afresh; expanding a cutoff leaves interior panels fixed.
function _nsegments(span, step)
    n = span / step
    0 <= n <= 16384 || throw(ArgumentError("unrepresentable or excessive panel count"))
    return max(1, ceil(Int, n))
end

function _breaks(a, ell, h, wall_points, tail, left_potential)
    xmax = min(7.0, tail) / a
    stop = min(max(8.0, 10ell), xmax)
    xmin = -ell * log(min(45.0, left_potential))
    b = Float64[xmin, stop]
    if ell > 0
        endwall = min(10ell, stop)
        append!(b, range(xmin, endwall; length = 1 + _nsegments(endwall - xmin, ell / wall_points)))
    end
    _nsegments(stop, h)
    append!(b, 0.0:h:stop)
    x, dh = stop, h
    while x < xmax
        dh *= 1.08
        x = min(xmax, x + dh)
        push!(b, x)
    end
    # Merge near-collisions of the overlapping barrier and plasma meshes.
    sep = 0.12 * (ell == 0 ? h : min(h, ell / wall_points))
    sort!(b)
    edges = [b[1]]
    for x in b
        x - last(edges) > sep && push!(edges, x)
    end
    last(edges) < xmax && push!(edges, xmax)
    if ell > 0 && left_potential > 45.0
        xl = -ell * log(left_potential)
        m = _nsegments(first(edges) - xl, ell / wall_points)
        prepend!(edges, range(xl, first(edges); length = m + 1)[1:end-1])
    end
    x = xmax
    dh = max(h, x - edges[end-1])
    while x < tail / a
        dh *= 1.08
        x = min(tail / a, x + dh)
        push!(edges, x)
    end
    return edges
end

function _composite(edges, order)
    rule = _rule(order)
    x, w = Float64[], Float64[]
    for i = 1:(length(edges)-1)
        h = edges[i+1] - edges[i]
        for j in eachindex(rule.x)
            push!(x, muladd(rule.x[j], h, edges[i]))
            push!(w, h * rule.w[j])
        end
    end
    return x, w
end

function _quadrature(a, s, time_order, time_scale, velocity_order, time_cutoff, velocity_cutoff)
    base = min(9.0, time_cutoff) / (a * s)
    edges = [0.0]
    for (stop, dt) in
        ((min(8.0, base), 0.35), (min(32.0, base), 0.8), (base, 1.5), (time_cutoff / (a * s), 1.5))
        start = last(edges)
        if stop > start
            n = _nsegments(stop - start, dt * time_scale)
            append!(edges, range(start, stop; length = n + 1)[2:end])
        end
    end
    t, tw = _composite(edges, time_order)
    vedge = [v for v in (0.0, 0.2, 0.5, 1.0, 2.0, 3.5, 5.5, 8.5) if v < velocity_cutoff]
    vp, wp = _composite(push!(vedge, velocity_cutoff), velocity_order)
    v = [-reverse(vp); vp]
    vw = [reverse(wp); wp] .* exp.(-v .^ 2 ./ 2) ./ sqrt(2π)
    return (; t, tw, v, vw)
end
