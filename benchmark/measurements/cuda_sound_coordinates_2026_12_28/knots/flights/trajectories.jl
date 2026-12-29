include("header.jl")
include("plasma.jl")
# Independent reference uses the continuous cardinal splines and sums
# all adjacent periodic copies. No package stencils, FFT, push or solve.
function kernel(shape, s)
    r = abs(s)
    shape isa NGP && return -0.5 <= s < 0.5 ? 1.0 : 0.0
    shape isa CIC && return max(0.0, 1 - r)
    shape isa TSC && return r < 0.5 ? 0.75 - r * r : max(0.0, 1.5 - r)^2 * 0.5
    return r < 1 ? 2 / 3 - r * r + r * r * r / 2 : max(0.0, 2 - r)^3 / 6
end
function map_weights(g, x, shape)
    W = zeros(prod(g.n), size(x, 1))
    for i = 1:size(x, 1), (j, I) in enumerate(CartesianIndices(g.n))
        W[j, i] = prod(1:length(g.n)) do d
            z = x[i, d] / g.dx[d] - (I[d] - 1)
            sum(kernel(shape, z + l * g.n[d]) for l = -1:1)
        end
    end
    return W
end
function spectral(g)
    N = prod(g.n)
    M = ntuple(_ -> zeros(N, N), 3)
    for d in eachindex(g.n),
        (i, I) in enumerate(CartesianIndices(g.n)),
        (j, J) in enumerate(CartesianIndices(g.n))

        all(q -> q == d || I[q] == J[q], eachindex(g.n)) || continue
        M[d][i, j] =
            -sum(
                2 * (2π * m / g.L[d]) * sinpi(2 * m * (I[d] - J[d]) / g.n[d]) for
                m = 1:((g.n[d]-1)÷2)
            ) / g.n[d]
    end
    return M
end
function rot(M, F)
    return hcat(
        M[2] * F[:, 3] - M[3] * F[:, 2],
        M[3] * F[:, 1] - M[1] * F[:, 3],
        M[1] * F[:, 2] - M[2] * F[:, 1],
    )
end
function cross_rows(U, B)
    return hcat(
        (U[:, j] .* B[:, k] .- U[:, k] .* B[:, j] for (j, k) in ((2, 3), (3, 1), (1, 2)))...,
    )
end
function balance(g, M, n, u, B)
    J = rot(M, B)
    gp = hcat((m * (g.Te * n) for m in M)...)
    E = (cross_rows(J, B) - gp) ./ n - cross_rows(u, B)
    return (; n, u, B, E, J, gp)
end
function deposit(g, W, v)
    weights = Float64.(g.p.weight)
    n = W * weights
    u = (W * (v .* weights)) ./ n
    return n / prod(Float64.(g.dx)), u
end
rows(t) = hcat((vec(Float64.(u)) for u in t)...)
function reference_initial(g, shape, M)
    x, v, B = rows(g.p.x), rows(g.p.v), rows(g.B)
    W = map_weights(g, x, shape)
    n, u = deposit(g, W, v)
    F = balance(g, M, n, u, B)
    return (; x, v, W, F, last = 0.0, lead = B, lag = B)
end
function reference_next(g, shape, M, a, h, cam)
    e, b = a.W' * a.F.E, a.W' * a.F.B
    # Solve the linear velocity midpoint equation directly at fixed E and B.
    p = a.last == 0 ? a.v - (h / 2) * (e + cross_rows(a.v, b)) : a.v
    k = a.last == 0 ? h : (a.last + h) / 2
    v = similar(p)
    for j = 1:size(v, 1)
        bx, by, bz = b[j, :]
        H = [0.0 bz -by; -bz 0.0 bx; by -bx 0.0] * (k / 2)
        v[j, :] = (I - H) \ ((I + H) * p[j, :] + k * e[j, :])
    end
    drift(t) = mod.(a.x .+ t .* v[:, 1:length(g.n)], collect(Float64.(g.L))')
    x = drift(h)
    W = map_weights(g, x, shape)
    m = map_weights(g, drift(h / 2), shape)
    nm, um = deposit(g, m, v)
    rhs(B) = -rot(M, balance(g, M, nm, um, B).E)
    B = a.F.B
    s = h / 2
    if !cam
        for j = 1:2
            k1 = rhs(B)
            k2 = rhs(B + s / 2 * k1)
            k3 = rhs(B + s / 2 * k2)
            k4 = rhs(B + s * k3)
            B = B + s / 6 * (k1 + 2k2 + 2k3 + k4)
        end
        lead = lag = B
    else
        lead, lag = h == a.last ? (a.lead, a.lag) : (B, B)
        lag = lag + s / 2 * rhs(lead)
        for j = 1:2
            lead = lead + s * rhs(lag)
            lag = lag + (j == 2 ? s / 2 : s) * rhs(lead)
        end
        B = (lead + lag) / 2
    end
    n, u = deposit(g, W, v)
    w = balance(g, M, n, u, B)
    vp = v + h / 2 * (W' * w.E + cross_rows(v, W' * B))
    _, up = deposit(g, W, vp)
    F = balance(g, M, n, up, B)
    return (; x, v, W, F, last = h, lead, lag)
end
function compare(g, a, s, cam)
    c = core(s, cam)
    p = only(c.species)
    x = mod.(rows(p.x) + rows(only(c.offsets)), collect(Float64.(g.L))')
    f = c.fields
    e = Float64[]
    for (v, w) in (
        (x, a.x),
        (rows(p.v), a.v),
        (vec(f.n), a.F.n),
        (rows(f.ui), a.F.u),
        (rows(f.B), a.F.B),
        (rows(f.E), a.F.E),
        (rows(f.J), a.F.J),
        (rows(f.gradp), a.F.gp[:, 1:length(g.n)]),
        (vec(f.pe), g.Te * a.F.n),
        (vec(f.ninv), 1.0 ./ a.F.n),
    )
        push!(e, maximum(abs, v .- w))
    end
    if cam
        push!(e, maximum(abs, rows(s.pair.lead) .- a.lead), maximum(abs, rows(s.pair.lag) .- a.lag))
    end
    return e
end
function timedstep(st, h)
    CUDA.synchronize()
    before = CUDA.used_memory()
    trial = @timed begin
        step!(st; dt = h)
        CUDA.synchronize()
    end
    return (trial.time, trial.bytes, CUDA.used_memory() - before)
end
function check(n, shape, cam)
    g = plasma(n)
    M = spectral(g)
    ctx, stream = CUDA.context(), CUDA.stream()
    st = init!(make_hybrid(g, shape, cam))
    s = snap(st, cam)
    a = reference_initial(g, shape, M)
    err = compare(g, a, s, cam)
    @test maximum(err) < 2e-5
    x0, v0, B0 = copy(a.x), copy(a.v), copy(a.F.B)
    for h in (g.h, g.h, g.h / 2)
        a = reference_next(g, shape, M, a, Float64(h), cam)
        step!(st; dt = h)
        t = snap(st, cam)
        err = max.(err, compare(g, a, t, cam))
        @test maximum(err) < 2e-5
        @test ctx == CUDA.context() && stream == CUDA.stream()
        @test_throws ArgumentError step!(st; dt = -h)
        @test isequal(snap(st, cam), t)
    end
    @test all(maximum(abs, a.x - x0; dims = 1) .> 1e-5)
    @test all(maximum(abs, a.v - v0; dims = 1) .> 1e-5)
    @test all(maximum(abs, a.F.B - B0; dims = 1) .> 1e-5)
    @test all(
        x -> x isa CUDA.CuArray,
        (st.fields.B..., st.fields.E..., st.fields.n, only(st.species).x..., only(st.species).v...),
    )
    timings = [timedstep(st, g.h) for _ = 1:8]
    println("TRACK ", (n, shape, cam, maximum(err), err))
    println(
        "COST ",
        (
            n,
            shape,
            cam,
            sort(first.(timings))[4],
            minimum(getindex.(timings, 2)),
            extrema(last.(timings)),
        ),
    )
    flush(stdout)
end
@testset "Coupled periodic trajectory against dense spectral reference" begin
    for n in ((5, 4), (5, 3, 4)), shape in (NGP(), CIC(), TSC(), PCS()), cam in (false, true)
        check(n, shape, cam)
    end
end
