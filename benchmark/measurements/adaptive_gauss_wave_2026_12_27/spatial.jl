function measure(n, s, refined)
    L = (1.0, 2 / n, 2 / n)
    N = (n, 2, 2)
    refs = refined ? Tuple((0, Tuple(i)) for i in CartesianIndices(N) if i[1] > n ÷ 2) : ()
    mesh = CartesianAMRHierarchy(N, L, refs; periodic = true)
    t = AdaptiveYeeTopology(mesh)
    field = AdaptiveMaxwellVacuum(t)
    dx = Float64[e.upper[e.axis] - e.lower[e.axis] for e in t.edges]
    da = Float64[prod(f.upper[i] - f.lower[i] for i = 1:3 if i != f.axis) for f in t.faces]
    x0 = 1 / 2 - s / 32
    arg(x) = 2 * (Float64(x) - x0)
    e = Q[a.axis == 2 ? dx[i] * cospi(arg(a.lower[1])) : 0.0 for (i, a) in enumerate(t.edges)]
    et = Q[
        a.axis == 2 ? dx[i] * s * (2 * pi) * sinpi(arg(a.lower[1])) : 0.0 for
        (i, a) in enumerate(t.edges)
    ]
    function face(i, a, differentiated)
        a.axis == 3 || return 0.0
        x, y = Float64(a.lower[1]), Float64(a.upper[1])
        coeff = da[i] * sinc(y - x)
        angle = arg((x + y) / 2)
        return differentiated ? coeff * (2 * pi) * sinpi(angle) : coeff * s * cospi(angle)
    end
    b = Q[face(i, a, false) for (i, a) in enumerate(t.faces)]
    bt = Q[face(i, a, true) for (i, a) in enumerate(t.faces)]
    re = H._amv_adjoint_curl(field, b) - et
    rb = -adaptive_yee_curl(t, e) - bt
    he, hb = field._hodge.electric, field._hodge.magnetic
    leaf = [H._ayh_leaf_square(he, re, i) for i in eachindex(t.addresses)]
    norm = H._ayh_square(he, re)
    @assert sum(leaf) == norm
    relE = sqrt(Float64(norm / H._ayh_square(he, et)))
    relB = sqrt(Float64(H._ayh_square(hb, rb) / H._ayh_square(hb, bt)))
    errE = abs.(Float64.(re) ./ dx)
    crossE = maximum(errE[i] for (i, a) in enumerate(t.edges) if a.axis != 2)
    errB = maximum(abs, Float64.(rb) ./ da)
    @assert errB < 128 * n * eps(Float64)
    if !refined
        check = maximum(abs, (Float64.(re) - (sinc(1 / n)^2 - 1) .* Float64.(et)) ./ dx)
        @assert check < 128 * n * eps(Float64)
    end
    q0 = H._amv_electric_charge(field, H._ayh_apply(he, e))
    qt = H._amv_electric_charge(field, H._ayh_apply(he, et))
    faceleaf(i) = mesh.lower[i][1] in (0, 1 // 2) || mesh.upper[i][1] in (1 // 2, 1)
    fraction = Float64(sum(leaf[i] for i in eachindex(leaf) if faceleaf(i)) / norm)
    # The projected companion changes only the electric time derivative.
    # The load H^-1 C' M b is already in the complement of gradients.
    derivative_fraction = missing
    projected_relE = missing
    if refined && n <= 16
        project = projector(field, n)
        remainder = project(re)
        tangent = project(et)
        @assert remainder.clean == H._amv_adjoint_curl(field, b) - tangent.clean
        @assert H._ayh_square(he, remainder.clean) + H._ayh_square(he, remainder.p) == norm
        derivative_fraction = Float64(H._ayh_square(he, remainder.p) / norm)
        projected_relE =
            sqrt(Float64(H._ayh_square(he, remainder.clean) / H._ayh_square(he, tangent.clean)))
    end
    return (;
        n,
        s,
        refined,
        relE,
        relB,
        maxE = maximum(errE),
        crossE,
        errB,
        fraction,
        derivative_fraction,
        projected_relE,
        q0 = Float64(maximum(abs, q0)),
        qt = Float64(maximum(abs, qt)),
    )
end

function spatial()
    for s in (1, -1), refined in (false, true), n in (4, 8, 16, 32)
        GC.gc()
        r = @timed measure(n, s, refined)
        println((;
            r.value...,
            seconds = r.time,
            bytes = r.bytes,
            compile = r.compile_time,
            rss_B = Int(Sys.maxrss()),
        ))
        flush(stdout)
    end
end
