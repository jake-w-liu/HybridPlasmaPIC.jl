module YeeOpenStepOracle

# One complete external step of the bounded 1D3V Yee map with births and plate
# arrivals, written from the documented equations without a package stencil. It
# keeps exact rationals; only square roots of Lorentz factors are rounded, to
# 256 bits. The domain has unit length. A setup `s` has the fields
# n, c, dt, width, cells, peaks, layered, relativistic and terminal.
include("yee_charge_oracle.jl")
const O = YeeChargeOracle
const Q = Rational{BigInt}

# The package rounds each stage, so compare to a few dozen ulps of the larger of
# one and the reference. Fixed before any run.
const ULPS = 64
near(a, b, scale) = abs(Q(a) - Q(b)) <= ULPS * Q(eps(Float64)) * max(one(Q), Q(scale))
near(a, b) = near(a, b, abs(Q(b)))
allnear(a, b) = length(a) == length(b) && all(near(x, y) for (x, y) in zip(a, b))

spacing(s) = Q(1 // s.n)
wide_sqrt(x) = setprecision(() -> Q(sqrt(BigFloat(x))), BigFloat, 256)
lorentz(v, c) = 1 / wide_sqrt(1 - sum(abs2, v) / c^2)

# Average of the cloud's nodal weights over a uniform flight from x to y. The
# weights are piecewise cubic in position with breaks at node and edge offsets.
function path_nodes(s, x, y)
    x == y && return O.cloud_nodes(x, s.n, 1, s.width)
    lo, hi = minmax(x, y)
    knots = [lo, hi]
    for j = -1:(s.n+1), offset in (-s.width, zero(Q), s.width)
        point = j * spacing(s) + offset
        lo < point < hi && push!(knots, point)
    end
    sort!(unique!(knots))
    total = fill(zero(Q), s.n + 1)
    for (left, right) in zip(knots[1:end-1], knots[2:end])
        h = (right - left) / 4
        for (k, weight) in enumerate((7, 32, 12, 32, 7))
            total .+= h * 2 // 45 * weight .* O.cloud_nodes(left + (k - 1) * h, s.n, 1, s.width)
        end
    end
    return total ./ (hi - lo)
end

function gather(s, E, B, x)
    edges = [O.cloud_edge(x, e, s.n, 1, s.width) for e = 0:(s.n-1)]
    nodes = O.cloud_nodes(x, s.n, 1, s.width)
    dx = spacing(s)
    electric = (dx * sum(E[1] .* edges), sum(E[2] .* nodes), sum(E[3] .* nodes))
    return electric, (zero(Q), dx * sum(B[2] .* edges), dx * sum(B[3] .* edges))
end

crossed(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# One Boris step of half the external duration, in momentum per mass.
function kick(s, v, E, B, ratio)
    k = ratio * s.dt / 4
    momentum = s.relativistic ? lorentz(v, s.c) .* v : v
    start = momentum .+ k .* E
    inverse = s.relativistic ? 1 / wide_sqrt(1 + sum(abs2, start) / s.c^2) : one(Q)
    t = (k * inverse) .* B
    rotated = start .+ crossed(start, t)
    out = start .+ 2 .* crossed(rotated, t) ./ (1 + sum(abs2, t)) .+ k .* E
    return s.relativistic ? out ./ wide_sqrt(1 + sum(abs2, out) / s.c^2) : out
end
kick(s, p, E, B) = kick(s, p.v, gather(s, E, B, p.x)..., p.q / p.m)

# Edge field from the free left plate and all charge to its left.
function gauss(s, left, rows)
    charge = fill(zero(Q), s.n + 1)
    for p in rows
        charge .+= p.q * p.w .* O.cloud_nodes(p.x, s.n, 1, s.width)
    end
    return [left + sum(charge[1:e]) for e = 1:s.n]
end

function damping(s, xi)
    rate = zero(Q)
    left, right = s.cells
    xi < left && (rate += s.peaks[1] * ((left - xi) / left)^2)
    xi > s.n - right && (rate += s.peaks[2] * ((xi - s.n + right) / right)^2)
    r = s.dt * rate / 4
    return (1 - r) / (1 + r)
end

function damp(s, E, B)
    s.layered || return E, B
    nodes = [damping(s, Q(i)) for i = 0:s.n]
    edges = [damping(s, Q(i) + 1 // 2) for i = 0:(s.n-1)]
    return [E[1], E[2] .* nodes, E[3] .* nodes], [B[1], B[2] .* edges, B[3] .* edges]
end

squares(fields) = sum(a -> sum(abs2, a), fields)
field_energy(s, E, B) = spacing(s) * (squares(E) + s.c^2 * squares(B)) / 2
kinetic(s, p) =
    p.m * p.w * (s.relativistic ? s.c^2 * (lorentz(p.v, s.c) - 1) : sum(abs2, p.v) / 2)
total_kinetic(s, rows) = sum((kinetic(s, p) for p in rows); init = zero(Q))

# Magnetic half, electric whole and magnetic half updates for (Ey,Bz), (Ez,By).
function maxwell(s, E, B, J, tau)
    dx, inner = spacing(s), 2:s.n
    half(E, B) = [B[1], B[2] .+ tau / 2 .* diff(E[3]) ./ dx, B[3] .- tau / 2 .* diff(E[2]) ./ dx]
    walls(a) = [zero(Q); a; zero(Q)]
    middle = half(E, B)
    scale = tau * s.c^2 / dx
    Ey = walls(E[2][inner] .- scale .* diff(middle[3]) .- J[2][inner])
    Ez = walls(E[3][inner] .+ scale .* diff(middle[2]) .- J[3][inner])
    closing = [E[1], Ey, Ez]
    return closing, half(closing, middle)
end

empty_current(s) = [fill(zero(Q), s.n), fill(zero(Q), s.n + 1), fill(zero(Q), s.n + 1)]
transfer_work(s, old, new) = spacing(s) * sum((old .- new) .* (old .+ new)) / 2
function exit_time(s, p)
    y = p.x + s.dt * p.v[1]
    return 0 < y < 1 ? nothing : ((y >= 1 ? one(Q) : zero(Q)) - p.x) / p.v[1]
end

# Damping, opening kick, births on both plates, grouped arrivals between sourced
# Maxwell segments, closing kick and damping. A terminal policy completes the
# closing kick and damping before its transfer. The longitudinal field comes
# from Gauss' law, so its current is a result and not an input.
function step(s, E, B, left, rows, births)
    opening = field_energy(s, E, B) + total_kinetic(s, rows) + total_kinetic(s, births)
    loss = field_energy(s, E, B)
    F, G = damp(s, E, B)
    loss -= field_energy(s, F, G)
    live = [merge(p, (; v = map(a -> Q(Float64(a)), kick(s, p, F, G)))) for p in rows]
    append!(live, births)
    for p in births
        iszero(p.x) && (left -= p.q * p.w)
    end
    J = empty_current(s)
    birth = death = transport = zero(Q)
    if !isempty(births)
        E1 = gauss(s, left, live)
        birth = transfer_work(s, F[1], E1)
        J[1] .+= F[1] .- E1
        F = [E1, F[2], F[3]]
    end
    live = [merge(p, (; hit = exit_time(s, p))) for p in live]
    hits = sort!(Q[p.hit for p in live if p.hit !== nothing])
    arrivals, elapsed = empty(live), zero(Q)
    for time in sort!(unique!([hits; s.dt]))
        tau = time - elapsed
        segment = empty_current(s)
        moved = [merge(p, (; x = p.x + tau * p.v[1])) for p in live]
        for (p, q) in zip(live, moved)
            weights = p.q * p.w * tau / spacing(s) .* path_nodes(s, p.x, q.x)
            for c = 2:3
                segment[c][2:s.n] .+= p.v[c] .* weights[2:s.n]
            end
        end
        E1 = gauss(s, left, moved)
        segment[1] .= F[1] .- E1
        after, G = maxwell(s, F, G, segment, tau)
        after[1] = E1
        for c = 1:3
            transport += spacing(s) * sum(segment[c] .* (F[c] .+ after[c])) / 2
            J[c] .+= segment[c]
        end
        F = after
        arriving = [p for p in moved if p.hit == time]
        live = [p for p in moved if p.hit != time]
        if !isempty(arriving)
            s.terminal && (arriving = [merge(p, (; v = kick(s, p, F, G))) for p in arriving])
            append!(arrivals, arriving)
            for p in arriving
                iszero(p.x) && (left += p.q * p.w)
            end
            E1 = gauss(s, left, live)
            death += transfer_work(s, F[1], E1)
            J[1] .+= F[1] .- E1
            # A terminal transfer follows the survivors' kick, so that kick
            # still sees the arriving cloud at its plate.
            if s.terminal
                live = [merge(p, (; x = Q(Float64(p.x)))) for p in live]
                live = [merge(p, (; v = kick(s, p, F, G))) for p in live]
            end
            F = [E1, F[2], F[3]]
        end
        elapsed = time
    end
    if !(s.terminal && !isempty(arrivals))
        live = [merge(p, (; x = Q(Float64(p.x)))) for p in live]
        live = [merge(p, (; v = kick(s, p, F, G))) for p in live]
    end
    loss += field_energy(s, F, G)
    F, G = damp(s, F, G)
    loss -= field_energy(s, F, G)
    wall = [total_kinetic(s, [p for p in arrivals if p.x == x]) for x in (0, 1)]
    closing = field_energy(s, F, G) + total_kinetic(s, live)
    total = closing - opening + loss + sum(wall) + death + birth
    receipts = (; arrivals, hits, wall, birth, death, transport, loss, total)
    return (; E = F, B = G, J, left, rows = live, receipts...)
end

exact_fields(fields) = [map(Q, a) for a in fields]
function marker_rows(species)
    return [
        (
            q = Q(ps.q),
            m = Q(ps.m),
            w = Q(ps.weight[p]),
            x = Q(ps.x[1][p]),
            v = ntuple(c -> Q(ps.v[c][p]), 3),
            population = s,
        ) for (s, ps) in enumerate(species) for p in eachindex(ps.weight)
    ]
end

# Compare stored values through receipt structs, whose default equality is
# identity because they hold vectors or big integers.
same(a, b) = isequal(a, b)
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(map(same, a, b))
same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && same(values(a), values(b))
function same_receipt(a, b)
    typeof(a) === typeof(b) || return false
    return all(name -> same(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
end

end
