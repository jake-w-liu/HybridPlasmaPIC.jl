function areas(t)
    dx = Q[e.upper[e.axis] - e.lower[e.axis] for e in t.edges]
    da = Q[prod(f.upper[d] - f.lower[d] for d = 1:3 if d != f.axis) for f in t.faces]
    return dx, da
end

# For each eight-child patch, precompute the columns of U = M_P K
# together with C' U and the diagonal of G = K' M_P K.
function operators(m)
    @assert length(m._levels) == 2 &&
            m._levels[1].subdivisions == 1 &&
            m._levels[2].subdivisions == 2
    f = m._field
    t = f.topology
    @assert all(t.periodic_axes)
    _, da = areas(t)
    k = ntuple(d -> Q[a.axis == d ? da[i] : 0 for (i, a) in enumerate(t.faces)], 3)
    groups = Dict{NTuple{3,Int},Vector{Int}}()
    for cell in m._levels[2].leaves
        level, index = t.addresses[cell]
        @assert level == 1
        parent = map(i -> cld(i, 2), index)
        push!(get!(groups, parent, Int[]), cell)
    end
    rows = Tuple{Vector{Pair{Int,Q}},Vector{Pair{Int,Q}},Q}[]
    for group in values(groups)
        @assert length(group) == 8
        volume = sum(t.cell_volumes[group])
        for d = 1:3
            u = fill(Z, length(t.faces))
            for cell in group
                H._ayh_add_leaf!(u, f._hodge.magnetic, k[d], cell, fill(Z, 3), fill(Z, 3))
            end
            for j = 1:3
                @assert sum(u .* k[j]) == (d == j ? volume : Z)
            end
            U = Pair{Int,Q}[i => q for (i, q) in enumerate(u) if !iszero(q)]
            ct = fill(Z, length(t.edges))
            for (id, v) in U, (edge, sign) in t.faces[id].edges
                ct[edge] += sign * v
            end
            CT = Pair{Int,Q}[i => q for (i, q) in enumerate(ct) if !iszero(q)]
            push!(rows, (U, CT, volume))
        end
    end
    return rows
end

function split_step(m, e, b, projection; check = false)
    field = m._field
    h = Q(m.dt)
    scratch = (fill(Z, length(b)), fill(Z, 3), fill(Z, 3))
    function kick!(d, flux, level, tau, terms)
        H._amr_maxwell_kick!(field, d, flux, m._levels[level], scratch, tau)
        terms === nothing && return
        sign = level == 1 ? 1 : -1
        for (U, CT, vol) in terms
            alpha = sign * tau * field._speed_squared * sum(v * flux[i] for (i, v) in U) / vol
            for (i, v) in CT
                d[i] += alpha * v
            end
        end
    end
    if check
        left, right = zero(e), zero(e)
        for level = 1:2
            kick!(left, b, level, h, projection)
            kick!(right, b, level, h, nothing)
        end
        @assert left == right
    end
    d0 = H._amr_maxwell_displacement(field, e, nothing)
    d, flux = copy(d0), copy(b)
    kick!(d, flux, 1, h / 2, projection)
    kick!(d, flux, 2, h / 4, projection)
    H._amr_maxwell_drift!(field, d, flux, h / 2)
    kick!(d, flux, 2, h / 2, projection)
    H._amr_maxwell_drift!(field, d, flux, h / 2)
    kick!(d, flux, 2, h / 4, projection)
    kick!(d, flux, 1, h / 2, projection)
    return H._amr_maxwell_finish(field, e, b, d0, d, flux, nothing, Z, nothing, nothing)
end

function layout(n, kind; count = 2, fine = false)
    N = kind == :static ? (count, count, count) : (n, 2, 2)
    L = map(i -> i / n, N)
    if fine
        mesh = CartesianAMRHierarchy(map(i -> 2i, N), L; periodic = true)
    else
        selected(i) = kind == :static ? isodd(i[1]) : i[1] > n ÷ 2
        refs = Tuple((0, Tuple(i)) for i in CartesianIndices(N) if selected(i))
        mesh = CartesianAMRHierarchy(N, L, refs; periodic = true)
    end
    return AdaptiveYeeTopology(mesh)
end

function exact(t, s, time)
    dx, da = areas(t)
    s == 0 && return zeros(length(dx)),
    Float64[face.axis == 3 ? da[i] : 0 for (i, face) in enumerate(t.faces)]
    x0 = 1 / 2 - s / 32
    wave(x) = cospi(2 * (Float64(x) - x0 - s * time))
    e = Float64[
        a.axis == 2 ? Float64(dx[i]) * wave(a.lower[1]) : 0 for (i, a) in enumerate(t.edges)
    ]
    b = Float64[
        a.axis == 3 ?
        Float64(da[i]) *
        s *
        wave((a.lower[1] + a.upper[1]) / 2) *
        sinc(Float64(a.upper[1] - a.lower[1])) : 0 for (i, a) in enumerate(t.faces)
    ]
    return e, b
end

function squared(field, e, b)
    return 2 * H._amr_maxwell_energy(field, Q.(e), Q.(b))
end

function errors(field, e, b, s, reference)
    t = field.topology
    ex, bx = reference.e, reference.b
    norm = sqrt(Float64(squared(field, Q.(e) - Q.(ex), Q.(b) - Q.(bx)) / squared(field, ex, bx)))
    dx, da = areas(t)
    de = Float64.(Q.(e) - Q.(ex)) ./ Float64.(dx)
    db = Float64.(Q.(b) - Q.(bx)) ./ Float64.(da)
    transverse = max(
        maximum(abs(de[i]) for (i, a) in enumerate(t.edges) if a.axis != 2),
        maximum(abs(db[i]) for (i, a) in enumerate(t.faces) if a.axis != 3),
    )
    opposite = 0.0
    if s != 0
        on_line(a) = all(i -> iszero(mod(a.lower[i], Q(t.L[i]))), 2:3)
        ey = Dict(a.lower[1] => de[i] for (i, a) in enumerate(t.edges) if a.axis == 2 && on_line(a))
        measure = Z
        for (i, a) in enumerate(t.faces)
            a.axis == 3 && on_line(a) || continue
            estimate = (ey[a.lower[1]] + ey[mod(a.upper[1], 1)]) / 2
            interval = a.upper[1] - a.lower[1]
            opposite += Float64(interval) * ((estimate - s * db[i]) / 2)^2
            measure += interval
        end
        @assert measure == 1
    end
    return (;
        norm,
        opposite = sqrt(opposite),
        maxE = maximum(abs, de),
        maxB = maximum(abs, db),
        transverse,
    )
end
