# Independent replay from the public artifact without the production driver.
using Test

rows(path) = [split(r, '\t') for r in readlines(joinpath(@__DIR__, path))[2:end]]
number(s) = parse(Float64, s)
mean(x) = sum(x) / length(x)
close(a, b) = isapprox(a, b; rtol = 5e-13, atol = 8eps())

function audit()
    runs = readlines(joinpath(@__DIR__, "seeds.txt"))
    means = rows("scalars.tsv")
    profiles = rows("profiles.tsv")
    metrics = rows("metrics.tsv")
    @test length(runs) == length(means) == 28
    @test length(metrics) == 92
    @test length(profiles) == 7 * 14 * 49
    for file in ("profiles.tsv", "scalars.tsv")
        prior = rows(joinpath("..", "run_51873906351", file))
        @test length(prior) == (file == "profiles.tsv" ? 1372 : 8)
        @test issubset(prior, rows(file))
    end
    decisions = Dict{String,Bool}()
    function verify(name, a, b, limit; absolute = false)
        m = only(filter(r -> first(r) == name, metrics))
        delta = absolute || iszero(b) ? abs(a - b) : abs(a / b - 1)
        @test close(a, number(m[2])) && close(b, number(m[3]))
        @test m[4] == (absolute ? "absolute" : "relative")
        @test close(delta, number(m[5])) && limit == number(m[6])
        @test m[7] == (delta <= limit ? "pass" : "fail")
        @test !haskey(decisions, name)
        decisions[name] = delta <= limit
    end
    scalar(code, q) = only(filter(r -> r[1] == code && r[3] == q, means))
    avg(code, q) = number(scalar(code, q)[4])
    function profile(code, q)
        a = filter(r -> r[1] == code && r[3] == q, profiles)
        @test [number(r[4]) for r in a] == collect(-12:0.5:12)
        return [number(r[5]) for r in a]
    end
    function compare(label, left, right)
        for q in ("speed", "compression", "overshoot")
            verify(label * "_" * q, avg(left, q), avg(right, q), 0.05)
        end
        for q in ("n_i", "Bz", "ux_shock", "uy", "pe", "Pxx", "Pyy", "Pzz")
            a, b = profile(left, q), profile(right, q)
            scale = q == "uy" ? maximum(abs, b) : abs(sum(b[i] - b[50-i] for i = 1:5)) / 5
            power = (a .- b) .^ 2
            gap = sqrt(mean(power)) / scale
            verify(label * "_" * q, gap, 0.0, startswith(q, "P") ? 0.1 : 0.05)
            if q in ("n_i", "Bz", "pe") && left == "resistive_mesh"
                # Integral location of the difference, with no shift or
                # refit. x <= -3 includes the first 19 of 49 samples.
                println((;
                    label,
                    q,
                    gap,
                    behind = sum(power[1:19]) / sum(power),
                    peak = (argmax(power) - 25) / 2,
                ))
            end
        end
    end
    for name in ("base", "mesh", "steps", "markers", "births", "separate_model", "zero_flux_model")
        group = [only(filter(startswith("resistive $name seed=$i "), runs)) for i = 1:4]
        reference = endswith(name, "_model")
        code = reference ? name : "resistive_" * name
        value(r, key) = number(split(last(split(r, key * " = ")), ",")[1])
        for q in ("speed", "compression", "overshoot", "resistivity")
            samples = [value(r, q) for r in group]
            m = mean(samples)
            se = sqrt(sum(abs2, samples .- m) / 12)
            row = scalar(code, q)
            @test close(number(row[4]), m) && close(number(row[5]), se)
        end
        reference && continue
        sums =
            [number.(split(only(match(r"jumps = \[([^\]]+)\]", r).captures), ", ")) for r in group]
        for (i, q) in enumerate(("mass", "magnetic", "momentum", "faraday"))
            verify(code * "_" * q * "_flux", mean([a[i] for a in sums]), 0.0, 0.05)
        end
        verify(
            code * "_created_energy",
            mean([value(r, "created_energy") for r in group]),
            0.0,
            0.02,
        )
        name == "base" || compare(code, code, "resistive_base")
    end
    compare("between_models", "resistive_mesh", "separate_model")
    compare("zero_flux", "resistive_mesh", "zero_flux_model")
    verify("resistivity", avg("resistive_mesh", "resistivity"), 0.5, 0.15; absolute = true)
    failures = sort([k for (k, v) in decisions if !v])
    println((; passed = count(values(decisions)), failures))
    @test length(decisions) == 92
    @test failures == ["between_models_Bz", "between_models_n_i", "between_models_pe"]
end
@testset "Reproduce all reported decisions, including failed comparisons" audit()
