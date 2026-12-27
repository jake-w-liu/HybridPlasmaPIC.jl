using HybridPlasmaPIC, SHA, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const Z = zero(Q)
const metric = Symbol(only(ARGS))
metric in (:standard, :slab_moments) || error("expected standard or slab_moments")

# Translate x=0 to the selected interface. The cuts in the periodically
# continued polynomial are always outside the tested stencils.
function check(n, a, b, widths, seam, side; verbose = false)
    c = 6 - a - b
    sign = (mod1(a + 1, 3) == b ? 1 : -1)
    N = ntuple(i -> i == a ? n : 2, 3)
    lengths = ntuple(i -> Float64(widths[i] * N[i]), 3)
    z = seam ? Z : Q(lengths[a]) / 2
    refs = Tuple((0, Tuple(i)) for i in CartesianIndices(N) if (i[a] > n ÷ 2) == side)
    m = CartesianAMRHierarchy(N, lengths, refs; periodic = true)
    t = AdaptiveYeeTopology(m)
    f = AdaptiveMaxwellVacuum(t; metric)
    he, hb = f._hodge.electric, f._hodge.magnetic
    centers = [(x[a] + y[a]) / 2 for (x, y) in zip(m.lower, m.upper)]
    mid(e) = (e.upper[a] + e.lower[a]) / 2
    coord(x) = seam && x > Q(lengths[a]) / 2 ? x - Q(lengths[a]) : x - z
    l(j) = t.edges[j].upper[b] - t.edges[j].lower[b]
    area(g) = (g.upper[a] - g.lower[a]) * (g.upper[b] - g.lower[b])
    r = Q[e.axis == b ? l(i) : Z for (i, e) in enumerate(t.edges)]
    e = Q[r[i] * coord(mid(v)) for (i, v) in enumerate(t.edges)]
    B = Q[g.axis == c ? area(g) * coord(mid(g)) : Z for g in t.faces]
    @assert all(iszero, adaptive_yee_divergence(t, B))
    db = adaptive_yee_curl(t, e)
    testfaces = [j for (j, g) in enumerate(t.faces) if abs(coord(mid(g))) < widths[a]]
    @assert all(db[j] == (t.faces[j].axis == c ? sign * area(t.faces[j]) : Z) for j in testfaces)
    function checkmean(M, y, d)
        vals = Tuple{Q,Q,Q}[]
        for (j, block) in enumerate(M.blocks)
            x = coord(centers[j])
            abs(x) < widths[a] || continue
            u = ntuple(
                i ->
                    sum(y[k] * row[i] for (k, row) in zip(block.entities, block.consistency)) /
                    block.volume - (i == d ? x : Z),
                3,
            )
            push!(vals, u)
        end
        return unique(vals)
    end
    em = checkmean(he, e, b)
    bm = checkmean(hb, B, c)
    q = H._amv_nodal_divergence(t, H._ayh_apply(he, e))
    re = H._amv_adjoint_curl_load(f, B) + sign * H._ayh_apply(he, r)
    edges = [i for (i, v) in enumerate(t.edges) if abs(coord(mid(v))) < widths[a]]
    nodes = [i for (i, v) in enumerate(t.vertices) if abs(coord(v[a])) < widths[a]]
    qmax = maximum(abs, q[nodes])
    rmax = maximum(abs, re[edges])
    if metric === :slab_moments
        # Exact integrated face samples of B_c = x²/2.
        bx = Q[
            g.axis == c ? area(g) * (coord(mid(g))^2 / 2 + (g.upper[a] - g.lower[a])^2 / 24) : Z for g in t.faces
        ]
        r2 = H._amv_adjoint_curl_load(f, bx) + sign * H._ayh_apply(he, e)
        @assert all(iszero, r2[edges])
    end
    if verbose
        @show em bm
        for i in edges
            !iszero(re[i]) || continue
            v = t.edges[i]
            maximum(abs, (v.lower[b], v.lower[c])) <= 1 || continue
            println((; axis = v.axis, position = v.lower, load_error = re[i]))
        end
    end
    return (;
        n,
        a,
        b,
        widths,
        seam,
        side,
        qmax,
        rmax,
        emmax = maximum(maximum(abs, row) for row in em),
        bmmax = maximum(maximum(abs, row) for row in bm),
    )
end
println((;
    VERSION,
    Threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    metric,
    cpu = Sys.CPU_NAME,
    script = bytes2hex(sha256(replace(read(@__FILE__, String), "\r\n" => "\n"))),
))
flush(stdout)
function go()
    total = 0
    failures = zeros(Int, 4)
    for n in (4, 8),
        widths in ((1, 1, 1), (1, 2, 3)),
        a = 1:3,
        b = 1:3,
        seam in (false, true),
        side in (true, false)

        a == b && continue
        GC.gc(false)
        result = @timed check(n, a, b, widths, seam, side; verbose = total == 0)
        total += 1
        v = result.value
        failures .+= .!iszero.((v.qmax, v.rmax, v.emmax, v.bmmax))
        println((;
            v...,
            elapsed = result.time,
            bytes = result.bytes,
            compile = result.compile_time,
            rss = Int(Sys.maxrss()),
        ))
        flush(stdout)
    end
    println((; total, failures))
    @assert all(iszero, failures)
end
go()
