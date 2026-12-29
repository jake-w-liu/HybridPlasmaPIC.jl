include("base.jl")
# Scalar oracle for irregular periods and independent kernel timings.
using Statistics
function rational_weight(p, u)
    d = abs(u)
    p == 2 && return max(0, 1 - d)
    p == 3 && return d <= 1 // 2 ? 3 // 4 - d^2 : max(0, 3 // 2 - d)^2 / 2
    d <= 1 ? 2 // 3 - d^2 + d^3 / 2 : max(0, 2 - d)^3 / 6
end
function irregular()
    Q = Rational{BigInt}
    count = 0
    rejected = 0
    worst = 0.0
    for m in (1, 2, 3, 5, 6, 7, 11),
        L in (0.625, 1.0, 1.1),
        (p, spline) in ((2, cic), (3, tsc), (4, pcs))

        g = setup((m,), (L,), spline, 8)
        xs = Float64[
            -floatmax(Float64),
            floatmax(Float64),
            2.0^53+2,
            -(2.0^53 + 2),
            nextfloat(2.0^90),
            prevfloat(-2.0^90),
            prevfloat(0.0),
            nextfloat(0.0),
            prevfloat(L),
            L,
            nextfloat(L),
            -L,
            0.0,
            L/2,
            prevfloat(-L),
            nextfloat(-L),
        ]
        targets = map(xs) do x
            u = mod(Q(x), Q(L)) * m / Q(L)
            [Float64(sum(rational_weight(p, u - j - r * m) for r = -2:2)) for j = 0:(m-1)]
        end
        W = reduce(hcat, targets)'
        baseline = Old._shares(g, reshape(xs, :, 1), nothing)
        fixed = Fix._shares(g, reshape(xs, :, 1), nothing)
        variant = Candidate._shares(g, reshape(xs, :, 1), nothing)
        @assert isequal(fixed, variant)
        count += length(xs)
        rejected += count_bad(baseline, W)
        worst = max(worst, maximum(abs, variant - W))
    end
    println((; count, rejected, worst))
    @assert worst < 16eps()
end
count_bad(x, y) = count(i -> !(maximum(abs, x[i, :] - y[i, :]) < 16eps()), axes(x, 1))
function batch(f, g, samples, owners, num)
    accum = 0.0
    for i = 1:num
        W = f(g, samples[mod1(i, length(samples))], owners)
        accum += W[mod1(i, length(W))]
    end
    accum
end
function run_batch(f, g, samples, owners, num)
    t = @timed batch(f, g, samples, owners, num)
    return (
        value = t.value,
        ns = t.time * 1e9 / num,
        bytes = t.bytes / num,
        gc = t.gctime * 1e9 / num,
    )
end
function kernels(io, name, g, start)
    samples = [start[1] .+ k / 32 for k = -5:5]
    owners =
        g.spline === nothing ? round.(Int, start[1][:, 1] ./ g.spacing[1], RoundNearestTiesUp) :
        nothing
    num = clamp(3_000_000 ÷ (length(g.charge) * prod(g.n)), 2048, 24000)
    methods = (Old._shares, Fix._shares, Candidate._shares)
    orders = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1), (2, 1, 3), (1, 3, 2))
    for f in methods
        batch(f, g, samples, owners, 32)
    end
    ratios = Float64[]
    fixed = Float64[]
    delta = Float64[]
    for j = 1:12
        GC.gc(false)
        runs = Dict(
            idx => run_batch(methods[idx], g, samples, owners, num) for idx in orders[mod1(j, 6)]
        )
        a, b, c = map(i -> runs[i], 1:3)
        @assert a.value == b.value == c.value
        push!(ratios, c.ns / a.ns)
        push!(fixed, c.ns / b.ns)
        push!(delta, c.bytes - a.bytes)
        println(
            io,
            join(
                (name, j, num, a.ns, b.ns, c.ns, a.bytes, b.bytes, c.bytes, a.gc, b.gc, c.gc),
                '	',
            ),
        )
    end
    println((;
        name,
        num,
        median_original = median(ratios),
        median_wrap_only = median(fixed),
        faster_old = count(<(1), ratios),
        faster_fix = count(<(1), fixed),
        median_byte_delta = median(delta),
    ))
    flush(stdout)
    flush(io)
end
function main()
    println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
    irregular()
    open(joinpath(folder, "kernel_tensor.tsv"), "w") do io
        println(
            io,
            "name	repeat	calls	old_ns	wrap_only_ns	dispatch_ns	old_bytes	wrap_only_bytes	dispatch_bytes	old_gc	wrap_only_gc	dispatch_gc",
        )
        for name in (
            "line_cic",
            "line_tsc",
            "line_pcs",
            "plane_cic",
            "plane_tsc",
            "plane_pcs",
            "box_pcs",
            "line_ngp",
        )
            g, y = problem(name)
            kernels(io, name, g, y)
        end
    end
end
@time main()
