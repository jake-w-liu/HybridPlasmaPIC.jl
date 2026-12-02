# Shared reduction for either provenance: integrate source * signed field over
# the entire evolution clock. Neither supplied nor prepared forces drive waves.
function conditional_integrals(c, a)
    times = a["time"]
    all(>(0), diff(times)) && first(times) <= c.seed_time < c.stop <= last(times) ||
        error("force snapshots do not bracket the full interval")
    first(c.ts) == c.seed_time &&
        last(c.ts) == c.stop &&
        length(c.ts) == length(c.current) &&
        all(>(0), diff(c.ts)) &&
        all(isfinite, c.current) || error("incorrect mechanical integration clock")
    hs = a["h"]
    !isempty(hs) && allunique(hs) && all(h -> isfinite(h) && h > 0, hs) ||
        error("invalid force steps")
    all(
            k ->
                length(a[k]) == length(times) &&
                    all(x -> length(x) == length(hs) && all(isfinite, x), a[k]),
            ("E_collision", "E_escape"),
        ) &&
        length(a["E_bath"]) == length(times) &&
        all(isfinite, a["E_bath"]) || error("wrong force table shape or values")
    knots = sort!(unique!(vcat(c.ts, filter(t -> c.seed_time <= t <= c.stop, times))))
    J = [interpolate(c.ts, c.current, t) for t in knots]
    # Exact integral of the product of two piecewise-linear functions on the
    # common knot partition, rather than quadrature across a derivative jump.
    function integral(field)
        F = [interpolate(times, field, t) for t in knots]
        return sum(
            (knots[i+1] - knots[i]) / 6 * (J[i] * (2F[i] + F[i+1]) + J[i+1] * (F[i] + 2F[i+1])) for
            i = 1:length(F)-1
        )
    end
    integrals = Dict[]
    for j in eachindex(a["h"])
        collision = getindex.(a["E_collision"], j)
        sb = getindex.(a["E_escape"], j) .+ a["E_bath"]
        wc = integral(collision)
        ws = integral(sb)
        push!(
            integrals,
            Dict(
                "h" => a["h"][j],
                "collision" => wc,
                "escape_bath" => ws,
                "total" => wc + ws,
                "endpoint_field" => interpolate(times, collision .+ sb, c.stop),
            ),
        )
    end
    return integrals
end
