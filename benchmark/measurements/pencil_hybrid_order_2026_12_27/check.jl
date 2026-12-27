# Recompute the distributed wave measurements independently from saved complex histories.
# Only Julia standard libraries are needed. No log text is evaluated as code.
using LinearAlgebra, Test

function target()
    # In units k = B0 = 1 and c = cos(k*dx/2), the transverse electron flow
    # is B + c*(v1 + 2v2)/3. The gyrofrequencies are 1 and 1/2. Drag removes
    # (v1-v2)/2 per unit time in the inverse mass shares 4/5 and 1/5.
    c = sqrt(0.5)
    A = ComplexF64[
        im im*c/3 im*2c/3
        im*c (im*(c^2/3-1)-2/5) (im*2c^2/3+2/5)
        im*c/2 (im*c^2/6+1/10) (im*(c^2/3-1/2)-1/10)
    ]
    return [exp(t * A)[1, 2] for t = 1:8]
end

function observations(row)
    history = split(first(split(last(split(row, "ComplexF64[")), "]")), ", ")
    @test length(history) == 8
    return parse.(ComplexF64, history)
end

# Average the real scalar products of unordered pairs explicitly. Each
# leave-one-out estimate removes the 15 pairs involving the omitted seed.
function estimate(group, reference)
    values = [observations(row) - reference for row in group]
    function logarithm(ids)
        pairs = sum(real(dot(values[i], values[j])) for i in ids for j in ids if i < j)
        return log2(pairs / (binomial(length(ids), 2) * sum(abs2, reference))) / 2
    end
    ids = 1:16
    errors = [logarithm(filter(!=(i), ids)) for i in ids]
    variance = (15 / 16) * sum(abs2, errors .- sum(errors) / 16)
    return (; logarithm = logarithm(ids), variance)
end

function field(row, key)
    value = last(split(row, "$key = "; limit = 2))
    return first(split(rstrip(value, ')'), ", "))
end
number(row, key) = parse(Float64, field(row, key))
same(a, b) = isapprox(a, b; rtol = 2e-11, atol = 1e-13)

function check_run(ranks, population; method = "direct", suffix = "")
    file = "$method-$ranks-$population$suffix.txt"
    mode, policy = if method == "opening"
        ("joined_boris", ":coulomb_joined_boris_coulomb")
    elseif method == "direct"
        ("boris", ":coulomb_boris_coulomb")
    elseif method == "joined"
        ("joined", ":coulomb_field_coulomb")
    else
        error("unknown kick policy")
    end
    rows = readlines(joinpath(@__DIR__, file))
    reference = target()
    @test number(first(rows), "ranks") == ranks
    @test number(first(rows), "per_slice") == population
    if !isempty(suffix)
        @test occursin("cells = (4, 4, 2)", first(rows))
    end
    @test occursin(policy, first(rows))
    samples = filter(startswith("(name = "), rows)
    fits = filter(startswith("(family = "), rows)
    metrics = filter(startswith("(metric = "), rows)
    @test length(samples) == 176 && length(fits) == 11 && length(metrics) == 10
    @test [number(row, "seed") for row in samples] == 481:656
    offset = passed = 0
    for (name, steps, order) in (
        ("one_sided", (0.5, 0.25, 0.125), 1),
        ("two_sided", (1.0, 0.5, 0.25), 2),
        ("unequal", (0.5, 0.25), 2),
        ("takizuka_abe", (0.5, 0.25, 0.125), 1),
    )
        estimates = map(steps) do step
            group = samples[(16offset+1):(16offset+16)]
            offset += 1
            row = fits[offset]
            @test all((group..., row)) do x
                field(x, "name") == ":$name" && number(x, "step") == step
            end
            e = estimate(group, reference)
            error = exp2(e.logarithm)
            @test same(number(row, "error"), error)
            @test same(number(row, "standard_error"), sqrt(e.variance) * log(2) * error)
            e
        end
        a, b = estimates[end-1:end]
        slope = a.logarithm - b.logarithm
        uncertainty = sqrt(a.variance + b.variance)
        error = exp2(b.logarithm)
        checks =
            [("order", slope, order, order == 1 ? 0.35 : 0.3), ("uncertainty", uncertainty, 0, 0.1)]
        order == 2 && push!(checks, ("error", error, 0, 0.015))
        for (kind, value, expected, limit) in checks
            key = "pencil_$(mode)_$(name)_$kind"
            row = only(filter(contains(key), metrics))
            @test same(number(row, "value"), value)
            @test number(row, "expected") == expected
            @test number(row, "limit") == limit
            delta = abs(value - expected)
            @test same(number(row, "delta"), delta)
            @test parse(Bool, field(row, "pass")) == (delta <= limit)
            passed += delta <= limit
        end
        println((; file, name, slope, uncertainty, error))
    end
    println((; file, passed, total = length(metrics)))
    return passed
end

@testset "Reproduce each reported decision, including failures" begin
    for n in (2, 4)
        @test check_run(n, 8192; method = "opening") == 10
    end
    for n in (4, 8)
        @test check_run(n, 8192; method = "opening", suffix = "-ywide") == 10
    end
    check_run(2, 4096)
    @test check_run(2, 8192) == 10
    @test check_run(4, 8192) == 10
    @test check_run(4, 8192; suffix = "-ywide") == 10
    @test check_run(4, 8192; method = "joined", suffix = "-ywide") == 9
    @test check_run(8, 8192; suffix = "-ywide") == 10
    @test check_run(8, 8192; method = "joined", suffix = "-ywide") == 9
end

@testset "Same load and mesh across rank counts" begin
    function compare_ranks(method, lo, hi, suffix)
        history(ranks) = filter(
            startswith("(name = "),
            readlines(joinpath(@__DIR__, "$method-$ranks-8192$suffix.txt")),
        )
        a, b = history(lo), history(hi)
        @test length(a) == length(b) == 176
        diff = maximum(zip(a, b)) do (x, y)
            @test all(k -> field(x, k) == field(y, k), ("name", "step", "seed"))
            maximum(abs, observations(x) .- observations(y))
        end
        println((; method, lo, hi, suffix, diff))
        @test diff <= 256eps()
    end
    compare_ranks("direct", 2, 4, "")
    compare_ranks("opening", 2, 4, "")
    for method in ("direct", "joined", "opening")
        compare_ranks(method, 4, 8, "-ywide")
    end
end

@testset "Fine trajectories after the clock and moment changes" begin
    crossed = readlines(joinpath(@__DIR__, "layouts.txt"))
    @test length(crossed) == 12
    for (ranks, population) in ((2, 4096), (4, 4096), (4, 8192))
        base = population == 4096 ? 2 : 4
        original = readlines(joinpath(@__DIR__, "direct-$base-$population.txt"))
        for seed in (513, 561, 593, 641)
            same_run(row) =
                number(row, "ranks") == ranks &&
                number(row, "per_slice") == population &&
                number(row, "seed") == seed
            candidate = only(filter(same_run, crossed))
            reference = only(filter(contains("seed = $seed,"), original))
            difference = maximum(abs, observations(candidate) .- observations(reference))
            @test difference == number(candidate, "difference")
            @test difference <= 256eps()
        end
    end
end

@testset "Gaussian scattering against an independent integral" begin
    # 1/(1 + t²) is the integral of exp(-x)*cos(tx) over x >= 0.
    # Taking the Gaussian expectation first leaves a smooth real integral.
    # Composite Simpson integration stops at 48 with tail below exp(-48).
    rows = readlines(joinpath(@__DIR__, "angles.txt"))
    @test length(rows) == 4
    for (row, h) in zip(rows, (0.5, 0.25, 0.125, 0.0625))
        variance = h / 8
        @test number(row, "h") == h && number(row, "variance") == variance
        f(x) = exp(-x - variance * x^2 / 2)
        steps = 1 << 17
        dx = 48 / steps
        terms = sum(i -> (isodd(i) ? 4 : 2) * f(i * dx), 1:(steps-1))
        loss = 2 * (1 - dx / 3 * (f(0) + f(48) + terms))
        for key in ("first", "second", "independent")
            @test abs(number(row, key) - loss) <= 1024eps()
        end
    end
end

digests(row) = [m.match for m in eachmatch(r"[0-9a-f]{64}", row)]
@testset "Continuation after a refused opening" begin
    written, replayed = readlines(joinpath(@__DIR__, "restart.txt"))
    @test length(digests(written)) == 4
    @test digests(written) == digests(replayed)
    original = readlines(joinpath(@__DIR__, "direct-2-4096.txt"))
    history = only(filter(contains("seed = 593,"), original))
    for row in (written, replayed)
        @test number(row, "source_count") == 32 && number(row, "source_time") == 8
        @test endswith(history, field(row, "a") * "])")
    end
end

@testset "Exact agreement across the occupancy sweep" begin
    readrun(file) = filter(contains(", s = "), readlines(joinpath(@__DIR__, file)))
    before, after = readrun("cost-before.txt"), readrun("cost-after.txt")
    @test length(before) == length(after) == 12
    for (a, b) in zip(before, after)
        @test length(digests(a)) == 2
        @test digests(a) == digests(b)
        @test all(key -> field(a, key) == field(b, key), ("n", "s", "a"))
    end
    for n in (2048, 8192, 65536)
        average(rows, key) = sum(number(r, key) for r in rows if number(r, "n") == n) / 3
        for key in ("time", "bytes")
            original, candidate = average(before, key), average(after, key)
            println((; n, key, original, candidate, ratio = candidate / original))
            @test candidate <= (n == 65536 ? 0.5 : 1.5) * original
        end
    end
end
