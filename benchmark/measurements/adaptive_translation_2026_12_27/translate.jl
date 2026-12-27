include("stamp.jl")

const mode = only(ARGS)
mode in ("baseline", "legacy", "fresh") || error("Choose baseline, legacy or fresh")
const options = mode == "legacy" ? (; legacy_numbering = true) : (;)
const Q = Rational{BigInt}
const corrected = mode == "fresh"

function slab(n, lengths, refined)
    refs = refined ? Tuple((0, Tuple(i)) for i in CartesianIndices(n) if isodd(i[1])) : ()
    return CartesianAMRHierarchy(n, lengths, refs; periodic = true)
end

function permutation(t, shift, entities)
    key(e, s) = (e.axis, mod.(e.lower .+ s, Q.(t.L)), e.upper .- e.lower)
    ids = Dict(key(e, (0, 0, 0)) => i for (i, e) in enumerate(entities))
    p = [ids[key(e, shift)] for e in entities]
    @assert sort(p) == eachindex(entities)
    return p
end

function trajectory(c, a, b, e)
    path = AdaptiveYeeTrajectory(a, b, 1)
    current = adaptive_yee_deposit_current(c, [path])
    electric = adaptive_yee_gather_electric(c, e, path)
    magnetic = adaptive_yee_gather_magnetic(c, adaptive_yee_curl(c.topology, e), path)
    @assert sum(electric .* (b .- a)) == sum(e .* current.impulse)
    out = zero(current.charge_before)
    for (edge, impulse) in zip(c.topology.edges, current.impulse)
        tail, head = edge.vertices
        out[tail] += impulse
        out[head] -= impulse
    end
    @assert out == current.charge_before - current.charge_after
    return (; current, electric, magnetic)
end

function particle(refined)
    stride = refined ? 2 : 1
    n = (2stride, 2, 2)
    mesh = slab(n, Float64.(n), refined)
    setup = @timed AdaptiveYeeCoupling(mesh; options...)
    c = setup.value
    t = c.topology
    println((; n, stride, setup_s = setup.time, setup_B = setup.bytes))
    for (name, a, b) in (
        (:diagonal, (1 // 8, 1 // 8, 1 // 8), (3 // 8, 3 // 8, 3 // 8)),
        (:oblique, (1 // 8, 1 // 7, 1 // 3), (5 // 8, 5 // 16, 11 // 32)),
        (:crossing, (3 // 4, 1 // 5, 1 // 7), (5 // 4, 3 // 4, 2 // 5)),
        (:coplanar, (0 // 1, 1 // 5, 1 // 7), (0 // 1, 3 // 4, 2 // 5)),
    )
        e = [mod(7i, 19) - 9 for i in eachindex(t.edges)]
        if !refined && name == :diagonal
            e = Int[edge.axis == 1 && edge.lower == (0, 1, 1) for edge in t.edges]
            @assert sum(e) == 1
        end
        left = trajectory(c, a, b, e)
        for shift in ((stride, 0, 0), (0, 1, 0), (0, 0, 1))
            p = permutation(t, shift, t.edges)
            nodes = Dict(x => i for (i, x) in enumerate(t.vertices))
            v = [nodes[mod.(x .+ shift, Q.(t.L))] for x in t.vertices]
            f = similar(e)
            f[p] = e
            right = trajectory(c, a .+ shift, b .+ shift, f)
            l, r = left.current, right.current
            @assert l.charge_before == r.charge_before[v] && l.charge_after == r.charge_after[v]
            di = maximum(abs, l.impulse - r.impulse[p])
            de = maximum(abs, left.electric .- right.electric)
            db = maximum(abs, left.magnetic .- right.magnetic)
            if !refined && name == :diagonal && shift[1] == 1
                work = (sum(e .* l.impulse), sum(f .* r.impulse))
                println((;
                    work,
                    delta_E = left.electric .- right.electric,
                    delta_B = left.magnetic .- right.magnetic,
                ))
                @assert corrected || work == (5 // 16, -1 // 16)
            end
            println((; name, shift, max_I = Float64(di), max_E = Float64(de), max_B = Float64(db)))
            corrected && @assert iszero(di) && iszero(de) && iszero(db)
        end
    end
    flush(stdout)
end

function field(n, T; refined = true, split = false)
    mesh = slab(n, T.((1, n[2] / 4, n[3] / 4)), refined)
    t = AdaptiveYeeTopology(mesh; options...)
    dt = T(1 / 128)
    dx = T[e.upper[e.axis] - e.lower[e.axis] for e in t.edges]
    da = T[prod(f.upper[j] - f.lower[j] for j = 1:3 if j != f.axis) for f in t.faces]
    # Integrate Ey = Bz = sin(4πx) on the edges and faces.
    e = T[s.axis == 2 && !split ? sinpi(4T(s.lower[1])) : 0 for s in t.edges] .* dx
    function profile(s)
        s.axis == 3 || return zero(T)
        split && return one(T)
        x, y = T(s.lower[1]), T(s.upper[1])
        return sinpi(2(x + y)) * sinc(2(y - x))
    end
    b = profile.(t.faces) .* da
    shifts = ((1 // 2, 0, 0), (0, 1 // 4, 0), (0, 0, 1 // 4))
    pe = map(s -> permutation(t, s, t.edges), shifts)
    pb = map(s -> permutation(t, s, t.faces), shifts)
    peak(v, p, widths) = map(i -> maximum(abs, (v[i] - v) ./ widths), p)
    @assert all(iszero, peak(e, pe, dx)) && all(iszero, peak(b, pb, da))
    function build()
        m = split ? AdaptiveMaxwellMultirate(t; dt) : AdaptiveMaxwellVacuum(t)
        return init!(m, e, b)
    end
    setup = @timed build()
    m = setup.value
    d = adaptive_maxwell_diagnostics(m)
    @assert all(iszero, d.electric_gauss) && all(iszero, d.magnetic_gauss)
    f = split ? m._field : m
    u = Q[edge.axis == 2 ? dx[i] : 0 for (i, edge) in enumerate(t.edges)]
    h = H._ayh_apply(f._hodge.electric, u)
    h_errors = map(p -> maximum(abs, h[p] - h), pe)
    @assert all(iszero, h_errors) == (corrected || !refined)
    first_step = @timed step_maxwell!(m, dt)
    elapsed = @timed for _ = 2:4
        step_maxwell!(m, dt)
    end
    d = adaptive_maxwell_diagnostics(m)
    @assert d.time == 4dt
    if split
        @assert d.electric_energy + d.magnetic_energy ==
                d.initial_energy + d.splitting_work + d.rounding_work
    end
    de, db = peak(f.electric, pe, dx), peak(f.magnetic, pb, da)
    @assert (all(iszero, de) && all(iszero, db)) == (corrected || !refined)
    println((;
        n,
        T,
        refined,
        split,
        h_errors,
        max_E = de,
        max_B = db,
        gauss = (Float64(maximum(abs, d.electric_gauss)), Float64(maximum(abs, d.magnetic_gauss))),
        setup_s = setup.time,
        setup_B = setup.bytes,
        first_s = first_step.time,
        last_three_s = elapsed.time,
        last_three_B = elapsed.bytes,
        rss_B = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

stamp(mode)
for refined in (false, true)
    particle(refined)
    field((4, 2, 2), Float64; refined)
end
field((4, 2, 2), Float32)
field((4, 2, 2), Float64; split = true)
field((4, 4, 4), Float64)
