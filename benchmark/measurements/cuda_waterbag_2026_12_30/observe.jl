module WarmMeasurement
using Test
import ..Waterbag as W

mesh(::Val{D}, m) where {D} = ntuple(_ -> m, D)
function initialize!(row, ::Val{D}, m, K) where {D}
    n = mesh(Val(D), m)
    u, w, r = W.seed(D, m, K, 1)
    for b = 1:K, (i, I) in enumerate(CartesianIndices(n))
        p = (b - 1) * prod(n) + i
        j = mod(sum(Tuple(I)) - D, m) + 1
        for d = 1:D
            row.x[d][p] = (I[d] - 1 + r[b]) * (W.L / m)
        end
        row.weight[p] = W.density * (W.L / m)^D * w[b]
        row.id[p] = p
        for d = 1:3
            row.v[d][p] = W.component(u[j, b], d, D) / W.gammaof(u[j, b])
        end
    end
    return row
end

# Energy, particle momentum and integrated charge, each divided by volume.
function totals(s)
    ps = only(s.species)
    u = only(s.proper)
    D = length(ps.x)
    volume = W.L^D
    coef = Float64(ps.m) / volume
    momentum = ntuple(3) do d
        coef * sum(p -> Float64(ps.weight[p]) * u[d][p], eachindex(ps.weight))
    end
    kinetic = sum(eachindex(ps.weight)) do p
        u2 = sum(d -> Float64(u[d][p])^2, 1:3)
        coef * Float64(ps.weight[p]) * u2 / (1 + sqrt(1 + u2 / W.light^2))
    end
    n = length(s.fields.rho)
    electric = sum(a -> sum(z -> Float64(z)^2, a), s.fields.E) / (2n)
    charge = sum(Float64, s.fields.rho) / n
    return (; momentum, kinetic, electric, energy = kinetic + electric, charge)
end

# An uncompensated sum over many equivalent translates can exceed a
# tight Fourier residual even for a constructed exact plane. Keep the
# componentwise two-sum errors separate from the leading complex sum.
function addmode(a, tail, b)
    h = a + b
    v = h - a
    return h, tail + ((a - (h - v)) + (b - v))
end

function check(row0, initial, s, z, ::Val{D}, m, K) where {D}
    n = mesh(Val(D), m)
    N = prod(n)
    T = eltype(s.fields.rho)
    row = only(s.species)
    u = only(s.proper)
    tol = T === Float32 ? 6e-5 : 1e-9
    @test row.id == row0.id && row.weight == row0.weight
    @test row.m == W.mass && row.q == W.q
    e1 = r1 = etail = rtail = 0.0 + 0.0im
    field = orbit = shell = transverse = 0.0
    vmax = 0.0
    for (i, I) in enumerate(CartesianIndices(n))
        j = mod(sum(Tuple(I)) - D, m) + 1
        f = (2 / N) * cispi(-2 * (j - 1) / m)
        r1, rtail = addmode(r1, rtail, f * s.fields.rho[i])
        field = max(field, abs(Float64(s.fields.rho[i]) - z.rho[j]))
        for d = 1:3
            expected = d <= D ? z.E[j] / sqrt(D) : 0.0
            field = max(field, abs(Float64(s.fields.E[d][i]) - expected))
            if d <= D
                e1, etail = addmode(e1, etail, f * Float64(s.fields.E[d][i]) / sqrt(D))
            end
        end
        for b = 1:K
            p = i + (b - 1) * N
            v2 = sum(d -> Float64(row.v[d][p])^2, 1:3)
            vmax = max(vmax, sqrt(v2))
            g = sqrt(1 + sum(d -> Float64(u[d][p])^2, 1:3) / W.light^2)
            ul = sum(d -> Float64(u[d][p]), 1:D) / sqrt(D)
            for d = 1:3
                q = W.component(z.u[j, b], d, D)
                v = Float64(row.v[d][p])
                orbit = max(orbit, abs(Float64(u[d][p]) - q), abs(v - q / W.gammaof(z.u[j, b])))
                shell = max(shell, abs(v - Float64(u[d][p]) / g))
                transverse = max(transverse, abs(Float64(u[d][p]) - W.component(ul, d, D)))
                if d <= D
                    dx = Float64(row.x[d][p]) - row0.x[d][p] - z.x[d, j+(b-1)*m]
                    orbit = max(orbit, abs(dx - W.L * round(dx / W.L)))
                end
            end
        end
    end
    e1 += etail
    r1 += rtail
    final = totals(s)
    dp = maximum(abs, final.momentum .- initial.momentum)
    de = final.energy - initial.energy
    de_err = abs(de - z.denergy)
    gauss = abs(im * W.kappa(D) * e1 - r1) / W.A
    error = abs(e1 - z.mode) / W.A
    @test abs(final.charge) < tol
    @test dp < tol && de_err < tol
    @test gauss < 64eps(T)
    @test vmax < W.light
    @test shell <= 8eps(T)
    @test max(transverse, orbit, field) < tol
    @test error < tol
    return (;
        e1,
        error,
        orbit,
        field,
        shell,
        transverse,
        vmax,
        charge = final.charge,
        gauss,
        dp,
        de,
        de_err,
    )
end

# Pure-host geometry and metric regression for test development. It is
# excluded from the CUDA experiment. It exercises no production solver.
function layout(::Type{T}, ::Val{D}, m, K) where {D,T}
    dims = mesh(Val(D), m)
    N = prod(dims)
    blank() = (;
        x = ntuple(_ -> zeros(T, N * K), D),
        v = ntuple(_ -> zeros(T, N * K), 3),
        id = zeros(Int, N * K),
        weight = zeros(T, N * K),
        q = T(W.q),
        m = T(W.mass),
    )
    row0 = initialize!(blank(), Val(D), m, K)
    row = deepcopy(row0)
    proper = map(similar, row.v)
    fields = (; E = ntuple(_ -> zeros(T, dims), 3), rho = zeros(T, dims))
    z = W.plane(D, m, 16; K)
    for (i, I) in enumerate(CartesianIndices(dims))
        j = mod(sum(Tuple(I)) - D, m) + 1
        fields.rho[i] = z.rho[j]
        for d = 1:D
            fields.E[d][i] = z.E[j] / sqrt(D)
        end
        for b = 1:K
            p = (b - 1) * N + i
            for d = 1:3
                proper[d][p] = W.component(z.u[j, b], d, D)
                row.v[d][p] = proper[d][p] / W.gammaof(z.u[j, b])
                if d <= D
                    row.x[d][p] = mod(row0.x[d][p] + z.x[d, j+(b-1)*m], W.L)
                end
            end
        end
    end
    u0 = W.seed(D, m, K, 1)
    total = W.invariants(u0.u, u0.w, zeros(m))
    initial =
        (; energy = total.energy, momentum = map(x -> x * W.mass * W.density, W.transverse(D)))
    s = (; species = (row,), proper = (proper,), fields)
    return check(row0, initial, s, z, Val(D), m, K)
end
end
