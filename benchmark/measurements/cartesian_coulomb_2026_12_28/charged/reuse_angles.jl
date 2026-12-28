# Run from the package root in the CUDA environment, outside MPI.
using LinearAlgebra
include(joinpath(@__DIR__, "portable", "header.jl"))
include(joinpath(pwd(), "benchmark", "support", "cuda_calls.jl"))
BLAS.set_num_threads(1)
const H = 1 / 16
const DRIFT = 1 / H
const K = 1 / 4
const FLOOR = 1 / 16
const SPEEDS = (0.375, 0.625, 0.75, 1.75)
const SEEDS = 70171:70174
const GRIDS = ((4096,), (64, 64), (16, 16, 16))
widths(n) = ntuple(d -> d == length(n) ? 1.0 : d == 1 ? 1.5 : 2.0, length(n))
wave(j) = (-2, -1, 2, 1)[mod1(j, 4)]
electric(j) = (2, -4, -2, 4)[mod1(j, 4)] / pi

# The first two rows of a mixed cell are the two single-use partners.
# Initial velocities coincide there. The self pair counts but its g vanishes.
function occupants(i, j, stride)
    block = div(j - 1, 4) * stride + mod(i - 1, stride)
    b = 5block
    q = mod1(j, 4)
    rows = if q == 1
        ((1, b + 1), (1, b + 2))
    elseif q == 2
        ((1, b + 3), (1, b + 4), (2, b + 1))
    elseif q == 3
        ((2, b + 2), (2, b + 3))
    else
        ((2, b + 4), (2, b + 5), (1, b + 5))
    end
    return rows, SPEEDS[mod1(block + 1, 4)]
end

function charged(n::NTuple{D}, T, seed) where {D}
    dx = widths(n)
    cells = prod(n)
    count = 5cells ÷ 4
    ps = [ParticleSet{D,T}(count; q = 2s - 3, m = s) for s = 1:2]
    for (i, I) in enumerate(CartesianIndices(n))
        rows, g = occupants(i, I[D], cells ÷ n[D])
        for (index, (s, z)) in enumerate(rows)
            for d = 1:D
                ps[s].x[d][z] = (I[d] - 0.75) * dx[d]
            end
            first = length(rows) == 2 ? index == 1 : s == 1
            ps[s].v[D][z] = DRIFT + (first ? g : -g) / 2
            ps[s].weight[z] = prod(dx)
            ps[s].id[z] = (s - 1) * count + z
        end
    end
    # Reduced masses 1/2, 2/3, 1. Occupancy/reuse = 2/2 in mixed cells.
    coulomb = (;
        seed,
        coulomb_log = K * [1/4 4/9; 4/9 1],
        weight_to_number = 8pi / H,
        epsilon0 = 1,
        u_floor = FLOOR,
    )
    st = cuda_electrostatic_stepper(
        n,
        map(T, n .* dx),
        map(resident, ps);
        dt = H,
        shape = NGP(),
        coulomb,
    )
    return init!(st)
end

norm3(v) = sqrt(sum(abs2, v))
scalar(a, b) = sum(a .* b)
function azimuth(g, next)
    # Spherical basis at the incoming velocity. Any fixed axis works at a pole.
    x, y, z = g
    r = hypot(x, y)
    e = r == 0 ? (1.0, 0.0, 0.0) : (-y / r, x / r, 0.0)
    f = r == 0 ? (0.0, 1.0, 0.0) : (-z * x / r, -z * y / r, r) ./ norm3(g)
    return mod(atan(scalar(next, f), scalar(next, e)) / (2pi), 1.0)
end
gauss(c, s) =
    c == -1 ? 1.0 :
    ccall((:erf, Base.Math.libm), Float64, (Float64,), sqrt((1 - c) / (2s * (1 + c))))
cdf(c, s) = s > 1 ? (1 - c) / 2 : gauss(c, s)
function angle!(sample, g, next, stale, initial)
    u = norm3(g)
    @assert u > FLOOR
    c = clamp(scalar(g, next) / (u * norm3(next)), -1.0, 1.0)
    phi = azimuth(g, next)
    s = K / u^3
    p = cdf(c, s)
    push!(
        sample,
        (
            p,
            phi,
            mod(p + phi, 1),
            mod(p - phi, 1),
            cdf(c, K / stale^3),
            cdf(c, 2s),
            cdf(c, K / u),
            gauss(c, s),
            cdf(c, K / initial^3),
        ),
    )
    return c
end
function score(x)
    sort!(x)
    n = length(x)
    return maximum(max(i - n * u, n * u - (i - 1)) for (i, u) in enumerate(x)) / sqrt(n)
end
function switch_probability(u)
    # For an initially Gaussian visit, a subsequent isotropic one is
    # equivalent to c < (9*(K^(1/3)/u)^2 - 5)/4.
    u^3 <= K && return 0.0
    threshold = clamp((9 * (cbrt(K) / u)^2 - 5) / 4, -1.0, 1.0)
    return 1 - gauss(threshold, K / u^3)
end

function inspect!(samples, n::NTuple{D}, T, s, start) where {D}
    cells = prod(n)
    phase = s.coulomb_source.phase
    @test (s.step, s.time, s.schema) == (1, H, 6)
    @test phase.total_triplets == phase.triplets == 0
    @test phase.total_pair_events == phase.pair_events == cells
    @test phase.cross.total_pair_events == phase.cross.pair_events == cells
    spacing = Float64(eps(T(DRIFT)))
    err_q = err_e = err_x = err_v = err_p = err_k = err_g = 0.0
    ambiguous = switched = 0
    expected = variance = 0.0
    ming = Inf
    dx = widths(n)
    shift = ntuple(d -> d == D ? DRIFT : 0.0, 3)
    for (i, I) in enumerate(CartesianIndices(n))
        j = I[D]
        rows, initial = occupants(i, j, cells ÷ n[D])
        for (state, target) in ((start, j), (s, j - 1))
            err_q = max(err_q, abs(Float64(state.fields.rho[I]) - wave(target)))
            for d = 1:3
                field = d == D ? electric(target) : 0.0
                err_e = max(err_e, abs(Float64(state.fields.E[d][I]) - field))
            end
        end
        opening = map(rows) do (a, z)
            ntuple(d -> Float64(s.coulomb_source.before[a][d][z]), 3) .- shift
        end
        closing = map(rows) do (a, z)
            ntuple(d -> Float64(s.species[a].v[d][z]), 3) .- shift
        end
        impulse = (0.0, 0.0, 0.0)
        work = 0.0
        for (slot, (a, z)) in enumerate(rows)
            p = start.species[a]
            acc = (2a - 3) * electric(j) / a
            for d = 1:3
                h = d == D ? H * acc : 0.0
                v = Float64(p.v[d][z])
                err_v = max(err_v, abs(opening[slot][d] - (v + h - shift[d])))
                d > D && continue
                x = Float64(p.x[d][z]) + H * (v + h / 2)
                r = rem(Float64(s.species[a].x[d][z]) - x, n[d] * dx[d], RoundNearest)
                err_x = max(err_x, abs(r))
                expected_cell = mod(I[d] - 1 + (d == D), n[d])
                @assert floor(Int, s.species[a].x[d][z] / dx[d]) == expected_cell
            end
            impulse = impulse .+ a .* (closing[slot] .- opening[slot])
            work += a * (sum(abs2, closing[slot]) - sum(abs2, opening[slot])) / 2
        end
        err_p = max(err_p, maximum(abs, impulse))
        err_k = max(err_k, abs(work))
        side = rows[1][1]
        g = opening[1] .- opening[end]
        u = norm3(g)
        ming = min(ming, u)
        if length(rows) == 2
            next = closing[1] .- closing[2]
            err_g = max(err_g, abs(norm3(next) - u))
            angle!(samples[side], g, next, u, initial)
            continue
        end
        @assert opening[1] == opening[2]
        # Recover the intermediate velocity from momentum balance. Only the
        # first single-use row should conserve energy against the opening
        # partner. Bound the effect of any ambiguous ordering on the tests.
        ratio = side / rows[3][1]
        held(i) = opening[3] .- ratio .* (closing[i] .- opening[i])
        residual(i) = abs(norm3(closing[i] .- held(i)) - u)
        r1, r2 = residual(1), residual(2)
        i1, i2 = r1 <= r2 ? (1, 2) : (2, 1)
        w = held(i1)
        first = closing[i1] .- w
        second = opening[i2] .- w
        last = closing[i2] .- closing[3]
        c = angle!(samples[2+side], g, first, u, initial)
        initial^3 < K <= u^3 && push!(samples[9], samples[2+side][end])
        v = norm3(second)
        # Storage rounding of the first row can also leave the
        # second speed too close to the variance switch to classify.
        ambiguous += max(r1, r2) <= 16spacing || abs(v - cbrt(K)) <= 4spacing
        ming = min(ming, v)
        err_g = max(err_g, min(r1, r2), abs(norm3(last) - v), abs(v - u * sqrt((5 + 4c) / 9)))
        p = switch_probability(u)
        expected += p
        variance += p * (1 - p)
        change = u^3 >= K && v^3 < K
        switched += change
        angle!(samples[4+side], second, last, u, initial)
        push!(samples[change ? 7 : 8], samples[4+side][end])
    end
    @test iszero(err_q) && err_e <= 32eps(T)
    @test err_x <= 2eps(T(n[D])) && err_v <= 4spacing
    @test err_p <= 8spacing && err_k <= 16spacing && err_g <= 16spacing
    @test ming > FLOOR
    errors = (err_q, err_e, err_x, err_v, err_p, err_k, err_g)
    return (; errors, switched, expected, variance, ambiguous, ming)
end

function continuation(n, T)
    seed = first(SEEDS)
    st = step!(charged(n, T, seed))
    current = snapshot(st)
    mktempdir() do dir
        paths = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(paths[1], st)
        archive_run(paths[2], st; rng_seed = seed)
        expected = snapshot(step!(st))
        for (loader, path) in zip((load_checkpoint!, load_archive!), paths)
            recovered = loader(charged(n, T, seed), path)
            @test isequal(snapshot(recovered), current)
            @test isequal(snapshot(step!(recovered)), expected)
        end
    end
end

function trial(n, T)
    samples = [NTuple{9,Float64}[] for _ = 1:9]
    summaries = map(SEEDS) do seed
        st = charged(n, T, seed)
        start = snapshot(st)
        if seed == SEEDS[2]
            copies = transfers(() -> step!(st))
            @test 0 < copies.downloaded < 4096 && copies.uploaded == 0
            println((; n, T, copies))
        else
            step!(st)
        end
        inspect!(samples, n, T, snapshot(st), start)
    end
    counts = length.(samples)
    @test all(==(prod(n) * length(SEEDS) ÷ 4), counts[1:6])
    @test sum(counts[7:8]) == sum(counts[5:6])
    @test counts[9] == counts[3] ÷ 4
    @test minimum(counts) >= 256
    errors = reduce((x, y) -> max.(x, y), getproperty.(summaries, :errors))
    speed = minimum(x -> x.ming, summaries)
    ambiguous = sum(x -> x.ambiguous, summaries)
    switched = sum(x -> x.switched, summaries)
    predicted = sum(x -> x.expected, summaries)
    sigma = sqrt(sum(x -> x.variance, summaries))
    z = (switched - predicted) / sigma
    # Include either possible order at every ambiguous contact. The two
    # conditional samples can also gain or lose those observations.
    scores = [score(getindex.(p, j)) for p in samples, j = 1:9]
    margin = [
        j <= 2 ? 0.0 :
        (j <= 6 || j == 9) ? ambiguous / sqrt(counts[j]) : 2ambiguous / sqrt(counts[j] - ambiguous) for j = 1:9
    ]
    residual = maximum(scores[:, 1:4] .+ margin)
    wrong = vec(maximum(scores[3:end, 5:end] .- margin[3:end]; dims = 1))
    println((;
        n,
        T,
        errors,
        speed,
        counts,
        ambiguous,
        switched,
        predicted,
        sigma,
        z,
        residual,
        wrong,
        scores,
    ))
    flush(stdout)
    @test abs(z) + ambiguous / sigma <= 5
    @test residual <= 3 && minimum(wrong) >= 5
end
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
flush(stdout)
@testset "Speed-dependent angles and two consecutive cross visits" begin
    for n in GRIDS, T in (Float32, Float64)
        continuation(map(x -> min(16, x), n), T)
        trial(n, T)
        GC.gc()
    end
end
