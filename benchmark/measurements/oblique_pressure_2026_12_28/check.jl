# Recheck the archived 36 decisions without running either solver.
using SHA, Test

const FILE_HASHES = Dict(
    "metrics42" => "fe043cc01bcf182cc8baa477034274e75f38c1d004a5520eb2293753c7546659",
    "profiles42" => "fbadfe30688e941a5075c3cf423da3b9b8950dcd6fd62144f29c76ddb45ea0a2",
    "metrics46" => "d9b613f6e761f38c09f73aaf5743bfd000f06325234b88d1f0b93fd58a9db15d",
    "profiles46" => "0ff951230ed2820e4181cda8d6eefe5bb3acb37f0609b3ebf1152bd7860ff069",
)
const SAMPLES = -15.0:0.5:5.0
const CHANNELS = ("B", "protons", "helium")
const RULES = (
    (42, "base", "published_base"),
    (42, "ten_percent", "published_ten_percent"),
    (42, "steps", "base"),
    (42, "width", "base"),
    (46, "mesh", "published_mesh"),
    (46, "mesh", "base"),
)
num(a) = parse(Float64, a)
avg(a) = sum(a) / length(a)
rms(a) = sqrt(sum(abs2, a) / length(a))
close(a, b) = isapprox(a, b; rtol = 5e-13, atol = 8eps())
function rows(file)
    data = replace(read(joinpath(@__DIR__, "$file.tsv"), String), "\r\n" => "\n")
    @test bytes2hex(sha256(replace(data, '\t' => ','))) == FILE_HASHES[file]
    return [split(row, '\t') for row in split(chomp(data), '\n')[2:end]]
end

function inspect_case(id)
    metrics = rows("metrics$id")
    profiles = rows("profiles$id")
    @test length(metrics) == length(unique(first.(metrics))) == (id == 42 ? 24 : 12)
    records = Dict(first(r) => r for r in metrics)
    scalars = Dict()
    for line in readlines(joinpath(@__DIR__, "scalars$id.txt"))
        name = first(split(line))
        for key in ("speed", "behind", "peak")
            scalars[(name, key)] = num(only(match(Regex("$key = ([^,]+)"), line).captures))
        end
    end
    runs = unique(first.(profiles))
    @test length(runs) == (id == 42 ? 6 : 3)
    @test length(profiles) == length(runs) * length(CHANNELS) * length(SAMPLES)
    table = Dict()
    for run in runs, channel in CHANNELS
        cut = [r for r in profiles if r[1] == run && r[2] == channel]
        @test [num(row[3]) for row in cut] == collect(SAMPLES)
        table[(run, channel)] = [num(row[4]) for row in cut]
    end
    failed = String[]
    seen = Set{String}()
    function verify(label, measured, expected, error, limit)
        row = records[label]
        @test close(num(row[2]), measured) && close(num(row[3]), expected)
        @test row[4] == "relative" && close(num(row[5]), error) && num(row[6]) == limit
        @test row[7] == (error <= limit ? "pass" : "fail")
        error > limit && push!(failed, label)
        push!(seen, label)
    end
    for (case, name, ref) in RULES
        case == id || continue
        external = startswith(ref, "published_")
        label = external ? ref : name
        for key in ("speed", "behind", "peak")
            metric = label * "_" * key
            measured = scalars[(name, key)]
            # Only the means of the simulated scalar histories survive in the log.
            # Published speed and field behind use the reference stored in the metric.
            expected = external ? num(records[metric][3]) : scalars[(ref, key)]
            if key == "peak"
                @test measured == maximum(table[(name, "B")])
                @test expected == maximum(table[(ref, "B")])
            end
            verify(metric, measured, expected, abs(measured - expected) / abs(expected), 0.05)
        end
        for key in CHANNELS
            a, b = table[(name, key)], table[(ref, key)]
            delta = a - b
            scale = key == "helium" ? maximum(b) : avg(b[SAMPLES.<=-10]) - avg(b[SAMPLES.>=3])
            @test scale > 0
            err = rms(delta) / scale
            metric = label * "_" * key * "_profile"
            verify(metric, err, 0.0, err, key == "B" ? 0.05 : 0.10)
            key == "B" || continue
            # Partition the original squared error. Every partial norm still
            # uses all 41 points in the denominator and the same reference.
            power = delta .^ 2
            masks = (SAMPLES .<= -3, abs.(SAMPLES) .< 3, SAMPLES .>= 3)
            parts = map(mask -> sum(power[mask]), masks)
            @test close(sum(parts), sum(power))
            contribution = sqrt.(parts ./ length(SAMPLES)) ./ scale
            @test close(sum(abs2, contribution), err^2)
            pos = argmax(power)
            println((;
                name,
                ref,
                err,
                contribution,
                shares = parts ./ sum(power),
                upstream = avg(a[last(masks)]),
                upstream_ref = avg(b[last(masks)]),
                largest_x = SAMPLES[pos],
                largest_delta = delta[pos],
            ))
        end
    end
    @test seen == keys(records)
    println((; id, passed = length(seen) - length(failed), failed))
    @test length(failed) == (id == 42 ? 6 : 4)
    return table
end

@testset "Archived oblique shock decisions and profile contributions" begin
    base = inspect_case(42)
    mesh = inspect_case(46)
    for key in CHANNELS
        @test base[("base", key)] == mesh[("base", key)]
        @test base[("published_base", key)] == mesh[("published_mesh", key)]
    end
end
