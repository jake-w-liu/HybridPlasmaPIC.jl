# Case 50 profile oracle. Uses only Julia stdlibs.
# Compare a real-space reduced solver against published sweeps and optional local snapshots.
using LinearAlgebra, Random, Serialization
BLAS.set_num_threads(1)
const folder = abspath(ENV["HPIC_ORDER_OUTPUT"])
const records = joinpath(pwd(), "benchmark", "measurements", "coupled_2026_12_27")
entries(file) = [split(line, '\t') for line in readlines(joinpath(records, file))[2:end]]
const sweeps =
    Dict((a, b, parse(Float64, c)) => parse(Float64, d) for (a, b, c, d) in entries("sweeps.tsv"))
const metrics = Dict(v[1] => parse(Float64, v[2]) for v in entries("metrics.tsv"))
const widths = Dict(
    (a, parse(Float64, b), parse(Int, c)) => (parse(Float64, d), parse(Int, e)) for
    (a, b, c, d, e) in entries("flights.tsv")
)
const t_end = 0.5
const proposals = exp2.(-4.0:-1.0:-8.0)
const tolerances = exp2.(-6.0:-2.0:-14.0)

# Periodic differentiation matrices acting directly on grid samples.
function operators(n, L)
    z = prod(n)
    axes = vec(collect(CartesianIndices(n)))
    D = map(1:3) do k
        k > length(n) && return zeros(z, z)
        [
            if i[k] == j[k] || any(d -> d != k && i[d] != j[d], 1:length(n))
                0.0
            else
                d = i[k] - j[k]
                θ = d / n[k]
                π / L[k] * (isodd(d) ? -1 : 1) * (iseven(n[k]) ? cospi(θ) : 1) / sinpi(θ)
            end for i in axes, j in axes
        ]
    end
    V = vcat(D...)
    G = -pinv(Matrix(V'))
    K = I + V' * G
    P = I + G * V' - kron(Matrix{Float64}(I, 3, 3), K .- 1 / z)
    A, B, C = D
    O = zeros(z, z)
    curl = [O -C B; C O -A; -B A O]
    @assert norm(curl * G, Inf) < 1e-12
    @assert norm(V' * P, Inf) < 1e-12
    @assert norm(P * P - P, Inf) < 1e-12
    @assert norm(P * ones(3z) .- 1, Inf) < 1e-12
    @assert norm(P * curl - curl, Inf) < 1e-12
    (; G, P, curl, axes, omega = opnorm(curl))
end

# Cardinal splines by the two-term recurrence, summing all periodic copies.
function basis(p, t)
    p == 1 && return -0.5 <= t < 0.5 ? 1.0 : 0.0
    abs(t) >= p / 2 && return 0.0
    return ((p / 2 + t) * basis(p - 1, t + 0.5) + (p / 2 - t) * basis(p - 1, t - 0.5)) / (p - 1)
end
function shares(g, x, own)
    np, D = size(x)
    W = ones(np, prod(g.n))
    if g.p == 1
        fill!(W, 0.0)
        for i = 1:np
            W[i, mod(own[i], g.n[1])+1] = 1.0
        end
        return W
    end
    for k = 1:D
        A = zeros(np, g.n[k])
        for i = 1:np
            z = x[i, k] / g.dx[k]
            head = floor(Int, z - g.p / 2) + 1
            for j = head:(head+g.p-1)
                A[i, mod(j, g.n[k])+1] += basis(g.p, z - j)
            end
        end
        for (j, index) in enumerate(g.axes), i = 1:np
            W[i, j] *= A[i, index[k]]
        end
    end
    W
end
function seed(name)
    D = occursin("line", name) ? 1 : occursin("plane", name) ? 2 : 3
    p = findfirst(s -> endswith(name, s), ("ngp", "cic", "tsc", "pcs"))
    n = D == 1 ? (8,) : D == 2 ? (8, 6) : (4, 3, 3)
    L = (1.0, 0.75, 0.75)[1:D]
    dx = L ./ n
    m = D == 1 ? 8 : 16
    q = vcat(fill(-2.0, m), fill(2.0, m))
    qm = vcat(fill(-2.0, m), fill(0.5, m))
    qvol = q .* (prod(n) / m)
    grid = (; operators(n, L)..., n, L, dx, qm, qvol, p)
    x = zeros(2m, D)
    v = zeros(2m, 3)
    rng = Xoshiro(1)
    for (ii, speed) in ((1:m, 0.4), (m+1:2m, 0.05))
        for d = 1:D
            x[ii, d] = rand(rng, m) .* L[d]
        end
        v[ii, 1] = speed .* (isodd.(1:m) .* (-2) .+ 1) .* (0.8 .+ 0.4 .* rand(rng, m))
        for d = 2:(D == 1 ? 2 : 3)
            v[ii, d] = speed .* (rand(rng, m) .- 0.5)
        end
    end
    Et = zeros(prod(n), 3)
    B = zeros(prod(n), 3)
    for (j, a) in enumerate(grid.axes)
        θ(d) = 2 * (a[d] - 1) / n[d]
        Et[j, 2] = sinpi(θ(1)) / 5
        if D == 1
            B[j, 3] = 0.5 + cospi(θ(1)) / 5
        else
            Et[j, 3] = cospi(θ(2)) / 5
            D == 3 && (Et[j, 1] = sinpi(θ(3)) / 5)
            B[j, 2] = cospi(θ(1)) / 5
            B[j, 3] = 0.5 + sinpi(θ(1)) / 5
        end
    end
    own = floor.(Int, x[:, 1] ./ dx[1] .+ 0.5)
    @assert maximum(abs, sum(shares(grid, x, own), dims = 2) .- 1) < 5e-15
    (; grid, y = (x, v, Et, B), own)
end

# Free electric state Et and unconstrained B. Lift only when sampled.
lift(g, W, Et) = Et + reshape(g.G * (W' * g.qvol), :, 3)
function physical(g, y, own)
    x, v, Et, B = y
    x, v, lift(g, shares(g, x, own), Et), B
end
function rates(g, y, own)
    x, v, Et, B = y
    W = shares(g, x, own)
    E = lift(g, W, Et)
    e = W * E
    b = W * B
    a = similar(v)
    for j in axes(v, 1)
        u = @view v[j, :]
        r = e[j, :] + cross(u, b[j, :])
        if length(g.n) > 1
            w = 1 - dot(u, u)
            w > 0 || throw(DomainError(w, "superluminal"))
            r = sqrt(w) * (r - u * dot(u, e[j, :]))
        end
        a[j, :] = g.qm[j] * r
    end
    j = g.P * vec(W' * (v .* g.qvol))
    dE = reshape(g.curl * vec(B) - j, :, 3)
    dB = reshape(-g.curl * vec(Et), :, 3)
    (v[:, 1:length(g.n)], a, dE, dB)
end
difference(g, a, b) =
    map(1:4) do i
        r = a[i] - b[i]
        if i == 1
            for k in eachindex(g.L)
                r[:, k] .= rem.(r[:, k], g.L[k], RoundNearest)
            end
        end
        r
    end
rms(g, a, b) = sqrt(sum(r -> sum(abs2, r) / length(r), difference(g, a, b)))
worst(g, a, b) = maximum(r -> maximum(abs, r), difference(g, a, b))

# With owners held fixed, x_H(t) is quadratic. Solve for the outgoing roots.
# Case 50 has single, transversal events with positive separations.
function crossing(g, y, own, k, h)
    g.p == 1 || return (h, 0, 0)
    idx = dir = 0
    for i in eachindex(own), s in (-1, 1)
        c = (own[i] + s / 2) * g.dx[1] - y[1][i, 1]
        u = y[2][i, 1]
        a = k[2][i, 1]
        disc = u * u + 2 * a * c
        disc > 0 || continue
        root = s * sqrt(disc)
        d = signbit(root) == signbit(u) ? 2 * c / (u + root) : (root - u) / a
        if 0 < d <= h
            h, idx, dir = d, i, s
        end
    end
    (h, idx, dir)
end
function solve(g, y, own, hmax, tol, icn, growth)
    own = copy(own)
    t = 0.0
    hint = hmax
    dt = Float64[]
    jumps = Int[]
    norms = Float64[]
    rejections = 0
    while t_end - t > 1e-13
        horizon = min(hint, t_end - t)
        a = rates(g, y, own)
        h, idx, dir = crossing(g, y, own, a, horizon)
        h > 1e-9 || error("step floor")
        lo = y .+ h .* a
        if length(g.n) > 1 && maximum(sum(abs2, lo[2], dims = 2)) >= 1.0
            hint = h / 2
            rejections += 1
            continue
        end
        b = rates(g, lo, own)
        hi = y .+ h / 2 .* (a .+ b)
        if icn
            pred = copy(hi[3])
            hi[3] .+= reshape((h / 2) .* (g.curl * vec(hi[4] - lo[4])), :, 3)
            # Correct both fields from the first predictor, using one curl of each.
            hi[4] .-= reshape((h / 2) .* (g.curl * vec(pred - lo[3])), :, 3)
        end
        e = worst(g, physical(g, hi, own), physical(g, lo, own)) / tol
        if e > 1
            hint = h / 2
            rejections += 1
            continue
        end
        hint = min(hmax, e <= 0.25 ? 2h : h)
        if idx != 0
            @assert dir * hi[2][idx, 1] > 0
            hi[1][idx, 1] = (own[idx] + dir / 2) * g.dx[1]
            own[idx] += dir
            if growth && horizon > hint && e * horizon^2 <= h^2
                hint = horizon
            end
        end
        t += h
        push!(dt, h)
        push!(jumps, Int(idx != 0))
        push!(norms, e)
        y = hi
    end
    (; ending = physical(g, y, own), dt, jumps, norms, rejections)
end
# Fifth-order Cash-Karp steps on the unconstrained state. The reference
# has no quadratic event path: recompute the smooth orbit at each cut.
function advance(g, y, own, h)
    k1 = h .* rates(g, y, own)
    k2 = h .* rates(g, y .+ (1 / 5) .* k1, own)
    k3 = h .* rates(g, y .+ (3 / 40) .* k1 .+ (9 / 40) .* k2, own)
    k4 = h .* rates(g, y .+ (3 / 10) .* k1 .- (9 / 10) .* k2 .+ (6 / 5) .* k3, own)
    k5 =
        h .*
        rates(g, y .- (11 / 54) .* k1 .+ (5 / 2) .* k2 .- (70 / 27) .* k3 .+ (35 / 27) .* k4, own)
    k6 =
        h .* rates(
            g,
            y .+ (1631 / 55296) .* k1 .+ (175 / 512) .* k2 .+ (575 / 13824) .* k3 .+
            (44275 / 110592) .* k4 .+ (253 / 4096) .* k5,
            own,
        )
    y .+ (37 / 378) .* k1 .+ (250 / 621) .* k3 .+ (125 / 594) .* k4 .+ (512 / 1771) .* k6
end
function reference(g, y, own, steps)
    jumps = 0
    own = copy(own)
    for k = 1:steps
        h = t_end / steps
        z = advance(g, y, own, h)
        if g.p == 1
            while true
                gap = z[1][:, 1] ./ g.dx[1] .- own
                idx = findall(x -> abs(x) > 0.5, gap)
                isempty(idx) && break
                i = only(idx)
                s = sign(gap[i])
                cut = (own[i] + s / 2) * g.dx[1]
                l, r = 0.0, h
                for _ = 1:43
                    m = (l + r) / 2
                    if s * (advance(g, y, own, m)[1][i, 1] - cut) > 0
                        r = m
                    else
                        l = m
                    end
                end
                y = advance(g, y, own, r)
                @assert s * y[2][i, 1] > 0
                y[1][i, 1] = cut
                own[i] += Int(s)
                jumps += 1
                h -= r
                z = advance(g, y, own, h)
            end
        end
        y = z
    end
    @assert jumps == (g.p == 1 ? 13 : 0)
    physical(g, y, own)
end

# Sharpest possible five-point fit shifts when every RMS endpoint
# error changes independently by at most an absolute amount d.
const coeff = [0.2, 0.1, 0.0, -0.1, -0.2]
fit(e) = sum(coeff .* log2.(e))
bound(e, d) = map(s -> fit(e .+ (s * d) .* sign.(coeff)), (-1.0, 1.0))
function minimum_shift(e)
    p = fit(e)
    1.75 <= p <= 2.25 && return 0.0
    l, r = 0.0, prevfloat(minimum(e))
    for _ = 1:55
        m = (l + r) / 2
        lo, hi = bound(e, m)
        if hi < 1.75 || lo > 2.25
            l = m
        else
            r = m
        end
    end
    l / minimum(e)
end

function study(name, settings, refsteps = 4096)
    (; grid, y, own) = seed(name)
    fine = reference(grid, y, own, refsteps)
    coarse = reference(grid, y, own, refsteps ÷ 2)
    dc = rms(grid, fine, coarse)
    for label in settings
        icn = startswith(label, "icn")
        growth = startswith(label, "event")
        controls = [("step", h, h, 1.0) for h in proposals]
        append!(controls, [("tolerance", e, 0.25, e) for e in tolerances])
        errors = Float64[]
        publ = Float64[]
        initial = physical(grid, y, own)
        maxstate = maxdt = maxnorm = 0.0
        profiles = 0
        for (kind, x, h, tol) in controls
            result = solve(grid, y, own, h, tol, icn, growth)
            err = rms(grid, result.ending, fine)
            tgt = sweeps[(label, kind, x)]
            push!(errors, err)
            push!(publ, tgt)
            if kind == "step"
                f = joinpath(folder, "$(label)-$(h).bin")
                if isfile(f)
                    data = deserialize(f)
                    @assert worst(grid, initial, data.opening) < 1e-13
                    maxstate = max(maxstate, worst(grid, result.ending, data.endpoint))
                    @assert data.details.rejects == result.rejections
                    @assert getproperty.(data.details.rows, :jumps) == result.jumps
                    maxdt =
                        max(maxdt, maximum(abs, getproperty.(data.details.rows, :dt) - result.dt))
                    maxnorm = max(
                        maxnorm,
                        maximum(abs, getproperty.(data.details.rows, :norm) - result.norms),
                    )
                    profiles += 1
                end
                if haskey(widths, (label, h, 1))
                    @assert !haskey(widths, (label, h, length(result.dt) + 1))
                    for i in eachindex(result.dt)
                        d, j = widths[(label, h, i)]
                        maxdt = max(maxdt, abs(result.dt[i] - d))
                        @assert j == result.jumps[i]
                    end
                end
            end
            open(joinpath(folder, "oracle4096_rows.tsv"), "a") do io
                println(
                    io,
                    join(
                        (
                            label,
                            kind,
                            x,
                            err,
                            tgt,
                            err - tgt,
                            length(result.dt),
                            result.rejections,
                            sum(result.jumps),
                            maximum(result.norms),
                        ),
                        "\t",
                    ),
                )
            end
        end
        step = fit(errors[1:5])
        tolerance = fit(errors[6:10]) / 2
        @assert abs(fit(publ[1:5]) - metrics[label*"_step_order"]) < 1e-13
        @assert abs(fit(publ[6:10]) / 2 - metrics[label*"_tolerance_order"]) < 1e-13
        radii = bound(publ[1:5], 0.05 * minimum(publ))
        floor = minimum_shift(publ[1:5])
        println((;
            label,
            step,
            tolerance,
            dc,
            refsteps,
            maxdiff = maximum(abs, errors - publ),
            maxstate,
            maxdt,
            maxnorm,
            profiles,
            grid.omega,
            radii,
            floor,
        ))
        flush(stdout)
    end
end

function main()
    println((; VERSION, BLAS = BLAS.get_num_threads(), threads = Threads.nthreads()))
    for name in ARGS
        alt = (name == "line_ngp" ? "event_" : "icn_") * name
        result = @timed study(name, (name, alt))
        println((; name, seconds = result.time, bytes = result.bytes, peak = Sys.maxrss()))
        flush(stdout)
        GC.gc()
    end
end
main()
