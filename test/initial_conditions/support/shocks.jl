# The shock models written with dense matrices. Every field is an array over (x, y, z), and a
# model with fewer dimensions has one cell along the others.
using HybridPlasmaPIC, LinearAlgebra, Random, Test

# First derivative between walls: central inside and one-sided at both ends.
function wall_derivative(n, h)
    D = zeros(n, n)
    for i = 1:n
        low, high = max(i - 1, 1), min(i + 1, n)
        D[i, low] -= 1 / ((high - low) * h)
        D[i, high] += 1 / ((high - low) * h)
    end
    return D
end

# Derivative of the trigonometric interpolant. The highest wave of an even grid has none.
function periodic_derivative(n, L)
    f = iseven(n) ? tan : sin
    return [j == k ? 0.0 : pi / L * cospi(j - k) / f(pi * (j - k) / n) for j = 1:n, k = 1:n]
end

function grid(sizes, lengths)
    n = ntuple(d -> d <= length(sizes) ? sizes[d] : 1, 3)
    L = ntuple(d -> d <= length(sizes) ? Float64(lengths[d]) : 1.0, 3)
    h = (L[1] / (n[1] - 1), L[2] / n[2], L[3] / n[3])
    y, z = periodic_derivative(n[2], L[2]), periodic_derivative(n[3], L[3])
    D = (wall_derivative(n[1], h[1]), y, z)
    # Second difference of the reduced models, zero at both walls.
    second = Matrix(Tridiagonal(ones(n[1] - 1), fill(-2.0, n[1]), ones(n[1] - 1))) ./ h[1]^2
    second[[1, end], :] .= 0
    volume = prod(h) .* [i in (1, n[1]) ? 0.5 : 1.0 for i = 1:n[1], _ = 1:n[2], _ = 1:n[3]]
    return (; n, L, h, D, second, volume, dimensions = length(sizes))
end

along(M, a, d) = mapslices(line -> M * line, a; dims = d)
cross_product(a, b) =
    (a[2] .* b[3] .- a[3] .* b[2], a[3] .* b[1] .- a[1] .* b[3], a[1] .* b[2] .- a[2] .* b[1])
function curl_of(g, F)
    d(axis, c) = along(g.D[axis], F[c], axis)
    return (d(2, 3) .- d(3, 2), d(3, 1) .- d(1, 3), d(1, 2) .- d(2, 1))
end

# Part of a linear cloud at `x` that every node receives.
function shares(g, x)
    hat(s) = max(0.0, 1 - abs(s))
    wall = [hat(x[1] / g.h[1] - (i - 1)) for i = 1:g.n[1]]
    ring(d) = [sum(k -> hat(x[d] / g.h[d] - (i - 1) - k * g.n[d]), -1:1) for i = 1:g.n[d]]
    y, z = ring(2), ring(3)
    return [wall[i] * y[j] * z[k] for i = 1:g.n[1], j = 1:g.n[2], k = 1:g.n[3]]
end

place(ps::ParticleSet{D}, p) where {D} = ntuple(d -> d <= D ? Float64(ps.x[d][p]) : 0.0, 3)
speed(ps, p) = map(v -> Float64(v[p]), ps.v)

# Density and flow. The flow is divided by at least the floor of the density.
function moments(g, ps, m)
    total, flow = zeros(g.n), ntuple(_ -> zeros(g.n), 3)
    for p in eachindex(ps.weight)
        share = ps.weight[p] .* shares(g, place(ps, p))
        total .+= share
        foreach((sum, v) -> sum .+= v .* share, flow, speed(ps, p))
    end
    return total ./ g.volume, map(a -> a ./ max.(total, m.nfloor .* g.volume), flow)
end

# The force on the ions. Friction with the electrons cancels the resistive field.
function ohm(g, n, u, B, pe, m)
    J = curl_of(g, B)
    drift, force = cross_product(u, B), cross_product(J, B)
    return ntuple(3) do c
        pressure = along(g.D[c], pe, c)
        -drift[c] .+ (force[c] .- pressure) ./ max.(n, m.nfloor)
    end
end

# Rate of change of the field. The boundary terms pull it to B0 at the inflow and, if `down`
# gives a strength and a value, to that value at x = 0. A third value of `down` is the electron
# pressure there.
function field_rate(g, u, B, m; down = nothing)
    if g.dimensions == 3
        E = map((a, j) -> m.η .* j .- a, cross_product(u, B), curl_of(g, B))
        rate = map(a -> -a, curl_of(g, E))
    else
        flux = along(g.D[1], u[1] .* B[3], 1) .+ along(g.D[2], u[2] .* B[3], 2)
        spread = along(g.second, B[3], 1) .+ along(g.D[2]^2, B[3], 2)
        rate = (zeros(g.n), zeros(g.n), m.η .* spread .- flux)
    end
    for (c, target) in enumerate((0, 0, m.B0))
        rate[c][end, :, :] .-= m.τ / (g.h[1] / 2) .* (B[c][end, :, :] .- target)
    end
    down === nothing || (rate[3][1, :, :] .-= down[1] / (g.h[1] / 2) .* (B[3][1, :, :] .- down[2]))
    return rate
end

# Advection, compression, Ohmic heat and conduction of the electron pressure. Each cell between
# two nodes passes on the pressure of its upwind node, extrapolated with the harmonic mean of the
# neighbouring slopes if they agree in sign. Both ends are prescribed.
function pressure_rate(g, u, B, pe, m)
    heat = (m.γe - 1) * m.η .* along(g.D[1], B[3], 1) .^ 2
    heat .+= get(m, :κe, m.η) .* along(g.second, pe, 1)
    p, v = vec(pe), vec(u[1])
    step = diff(p)
    harmonic(a, b) = a * b > 0 ? 2 / (1 / a + 1 / b) : 0.0
    half = [0.0; harmonic.(step[1:end-1], step[2:end]) ./ 2; 0.0]
    wind = (v[1:end-1] .+ v[2:end]) ./ 2
    passed = ifelse.(wind .> 0, (p.+half)[1:end-1], (p.-half)[2:end])
    work = (m.γe - 1) .* p[2:end-1] .* diff(wind)
    rate = [0.0; vec(heat)[2:end-1] .- (diff(wind .* passed) .+ work) ./ g.h[1]; 0.0]
    return reshape(rate, g.n)
end

function runge_kutta(rate, y, h)
    shifted(k, a) = map((p, q) -> p .+ a .* q, y, k)
    k1 = rate(y)
    k2 = rate(shifted(k1, h / 2))
    k3 = rate(shifted(k2, h / 2))
    k4 = rate(shifted(k3, h))
    return map((p, a, b, c, d) -> p .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d), y, k1, k2, k3, k4)
end

# Trapezoid step of a rate that is linear in the field up to a constant.
function trapezoid(rate, y, h)
    pack(fields) = reduce(vcat, map(vec, fields))
    size_of, count = size(y[1]), length(y[1])
    unpack(v) = ntuple(c -> reshape(v[(c-1)*count+1:c*count], size_of), 3)
    constant = pack(rate(map(zero, y)))
    unit(i) = [j == i ? 1.0 : 0.0 for j = 1:3count]
    L = reduce(hcat, [pack(rate(unpack(unit(i)))) .- constant for i = 1:3count])
    return unpack((I - h / 2 * L) \ ((I + h / 2 * L) * pack(y) .+ h .* constant))
end

# State after `NB` substeps of the field with the moments of the moved particles.
function advanced(g, ps, B, pe, m, dt, NB; solve = runge_kutta, energy = false, down = nothing)
    n, u = moments(g, ps, m)
    given = m.Te .* n .^ m.γe
    for _ = 1:(energy ? NB : 0)
        B = solve(B -> field_rate(g, u, B, m; down), B, dt / NB)
        pe = only(solve(pe -> (pressure_rate(g, u, B, only(pe), m),), (pe,), dt / NB))
        pe = max.(pe, m.nfloor * m.Te)
        pe[[1, end], :, :] = given[[1, end], :, :]
        down === nothing || length(down) < 3 || (pe[1, :, :] .= down[3])
    end
    for _ = 1:(energy ? 0 : NB)
        B = solve(B -> field_rate(g, u, B, m; down), B, dt / NB)
    end
    energy || (pe = given)
    return (; n, u, B, pe, E = ohm(g, n, u, B, pe, m))
end

# Boris kick and drift of every particle without the boundaries.
function moved(g, ps::ParticleSet{D}, state, dt) where {D}
    return map(eachindex(ps.weight)) do p
        x = place(ps, p)
        share = shares(g, x)
        E, B = map(F -> map(a -> sum(share .* a), F), (state.E, state.B))
        v = boris_kick(speed(ps, p)..., E..., B..., 1.0, Float64(dt))
        (; x = ntuple(d -> d <= D ? x[d] + dt * v[d] : 0.0, 3), v, id = ps.id[p])
    end
end

# Mirror at x = 0, periodic directions and loss behind x = Lx.
function kept(g, rows)
    folded = map(rows) do (; x, v, id)
        s = x[1] < 0 ? -1 : 1
        (; x = (s * x[1], mod(x[2], g.L[2]), mod(x[3], g.L[3])), v = (s * v[1], v[2], v[3]), id)
    end
    return filter(row -> row.x[1] <= g.L[1], folded)
end

# The fields of a model in the same form.
function state(g, sh)
    wide(a) = reshape(Float64.(a), g.n)
    none = zeros(g.n)
    if sh isa PerpShock3D
        B, E, u = map(F -> map(wide, F), (sh.B, sh.E, sh.u))
    else
        B, E = (none, none, wide(sh.Bz)), (wide(sh.Ex), wide(sh.Ey), none)
        u = map(wide, sh isa PerpShock2D ? (sh.ux, sh.uy, sh.uz) : (sh.ux, sh.uy))
    end
    return (; n = wide(sh.n), u, B, pe = wide(sh.pe), E)
end

shock(T, sizes, lengths; options...) =
    (PerpShock, PerpShock2D, PerpShock3D)[length(sizes)](sizes..., T.(lengths)...; options...)
start!(sh, ps::ParticleSet{D}) where {D} = (init_shock!, init_shock2d!, init_shock3d!)[D](sh, ps)
take_step!(sh, ps::ParticleSet{D}, dt; options...) where {D} =
    (step_shock!, step_shock2d!, step_shock3d!)[D](sh, ps, dt; options...)

# Ions with a mean density of one.
function ions(T, lengths, count; seed)
    D, rng = length(lengths), Xoshiro(seed)
    x = ntuple(d -> T.(lengths[d] .* rand(rng, count)), D)
    v = ntuple(_ -> T.(randn(rng, count)), 3)
    weight = T.(prod(lengths) / count .* (0.5 .+ rand(rng, count)))
    id, tag = UInt64.(100 .+ (1:count)), UInt32.(1:count)
    return ParticleSet{D,T}(x, v, weight, id, tag, one(T), one(T))
end

# Change every dynamic component of the field.
function disturb!(sh; seed)
    rng = Xoshiro(seed)
    for a in (sh isa PerpShock3D ? sh.B : (sh.Bz,))
        a .+= eltype(a).(0.3 .* randn(rng, size(a)))
    end
    return sh
end

parts(a::Tuple) = a
parts(a) = (a,)

function check_state(g, sh, expected; tolerance = 1000eps(eltype(sh.n)))
    actual = state(g, sh)
    @testset "$name" for name in keys(actual)
        # The model with one dimension does not store the third component of the flow.
        for (a, b) in zip(parts(actual[name]), parts(expected[name]))
            @test a ≈ b rtol = tolerance atol = tolerance
        end
    end
end

function check_particles(ps, rows)
    tolerance = 100eps(eltype(ps.weight))
    @test ps.id == [row.id for row in rows]
    @test ps.tag == ps.id .- 100
    column(name, c) = [getfield(row, name)[c] for row in rows]
    @testset "$name" for (name, arrays) in ((:x, ps.x), (:v, ps.v))
        for (c, a) in enumerate(arrays)
            @test a ≈ column(name, c) rtol = tolerance
        end
    end
end
