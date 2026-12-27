# Use G' as the incidence convention. The package's electric charge has
# the opposite sign. All comparisons use the same convention or a norm.
function incidence(f, e)
    displacement = H._ayh_apply(f._hodge.electric, e)
    q = fill(Z, length(f.topology.vertices))
    for (a, v) in zip(f.topology.edges, displacement)
        q[a.vertices[1]] -= v
        q[a.vertices[2]] += v
    end
    return q
end

# Translations through h in the two transverse directions leave the
# mesh, Hodge and incident fields invariant. One potential per orbit
# suffices. Check the result at all original vertices on each solve.
function projector(f, n)
    t = f.topology
    h = Q(1, n)
    key(x) = (x[1], mod(x[2], h), mod(x[3], h))
    bypoint = Dict(x => i for (i, x) in enumerate(unique(key.(t.vertices))))
    ids = [bypoint[key(x)] for x in t.vertices]
    k = length(bypoint) - 1
    function reduced(e)
        rhs = fill(Z, k)
        for (i, v) in zip(ids, incidence(f, e))
            i <= k && (rhs[i] += v)
        end
        return rhs
    end
    A = Matrix{Q}(undef, k, k)
    for j = 1:k
        A[:, j] = reduced(adaptive_yee_gradient(t, Q[i == j for i in ids]))
    end
    @assert issymmetric(A)
    factor = lu(A)
    function project(e)
        y = factor \ reduced(e)
        v = Q[i > k ? 0 : y[i] for i in ids]
        p = adaptive_yee_gradient(t, v)
        return checked_projection(f, e, p, v)
    end
    return project
end

function checked_projection(f, e, p, potential)
    t = f.topology
    clean = e - p
    @assert all(iszero, incidence(f, clean))
    @assert adaptive_yee_curl(t, clean) == adaptive_yee_curl(t, e)
    @assert iszero(dot(p, H._ayh_apply(f._hodge.electric, clean)))
    return (; clean, p, potential)
end

# Uniform-grid and constant-field inputs already satisfy discrete Gauss.
function identity_projector(f)
    return e -> checked_projection(f, e, zero(e), fill(Z, length(f.topology.vertices)))
end

function samples(f, project, s, time)
    e, b = exact(f.topology, s, time)
    @assert all(iszero, adaptive_yee_divergence(f.topology, Q.(b)))
    (; clean, p, potential) = project(Q.(e))
    change = H._ayh_square(f._hodge.electric, p)
    correction = sqrt(Float64(change / squared(f, e, b)))
    return (; raw = (; e, b), compatible = (; e = clean, b), p, potential, correction)
end

# q is the observed nodal change G' H (e_num - e_start). Use its exact
# infinity norm, including rounding at all intermediate steps.
function compatibility_bound(f, first, last, endpoint, q)
    he = f._hodge.electric
    p = first.p - last.p
    phi = first.potential - last.potential
    @assert adaptive_yee_gradient(f.topology, phi) == p
    p2 = H._ayh_square(he, p)
    ref2 = squared(f, last.raw.e, last.raw.b)
    error_e = Q.(endpoint.e) - Q.(last.raw.e)
    err2 = squared(f, error_e, Q.(endpoint.b) - Q.(last.raw.b))
    margin = maximum(abs, q) * sum(abs, phi)
    pairing = dot(p, H._ayh_apply(he, error_e))
    @assert pairing == p2 + dot(phi, q)
    @assert abs(pairing - p2) <= margin
    lower2 = iszero(p2) ? Z : max(Z, p2 - margin)^2 / p2
    @assert lower2 <= err2
    return (;
        ideal = sqrt(Float64(p2 / ref2)),
        lower = sqrt(Float64(lower2 / ref2)),
        necessary_fraction = iszero(err2) ? 0.0 : Float64(lower2 / err2),
    )
end
