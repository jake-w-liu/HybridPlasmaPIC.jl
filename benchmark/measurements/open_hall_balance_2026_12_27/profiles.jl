# Sensitivity of the published Case 41 discrepancies to changes in the profile means.
using SHA

const RUN =
    joinpath(@__DIR__, "..", "..", "..", "validation", "41_open_hall_shock", "run_51974675496")
const TABLE = replace(read(joinpath(RUN, "profiles.tsv"), String), "\r\n" => "\n")
const ROWS = split.(split(chomp(TABLE), '\n')[2:end], '\t')
const METRICS = split.(readlines(joinpath(RUN, "metrics.tsv"))[2:end], '\t')

function profile(code, name)
    rows = filter(r -> r[1] == code && r[3] == name, ROWS)
    @assert parse.(Float64, getindex.(rows, 4)) == collect(-12:0.5:12)
    values = parse.(Float64, getindex.(rows, 5))
    errors = parse.(Float64, getindex.(rows, 6))
    @assert all(isfinite, values) && all(e -> isfinite(e) && e >= 0, errors)
    return values, errors
end

mean(x) = sum(x) / length(x)
rms(x) = sqrt(mean(abs2.(x)))

function compare(name)
    hall, eh = profile("resistive_mesh", name)
    rate, er = profile("separate_model", name)
    flux, _ = profile("zero_flux_model", name)
    discrepancy = hall .- rate
    change = flux .- rate
    jump = abs(mean(rate[1:5] .- rate[45:49]))
    jump_error = mean(er[1:5] .+ er[45:49])
    # Minimize each point's absolute difference and maximize the denominator.
    # Simultaneous attainment of both extrema is unnecessary for a lower bound.
    lower(k) = rms(max.(abs.(discrepancy) .- k .* (eh .+ er), 0)) / (jump + k * jump_error)
    metric = only(filter(r -> first(r) == "between_models_" * name, METRICS))
    @assert isapprox(lower(0), parse(Float64, metric[5]); rtol = 5e-13)
    @assert lower(2) > parse(Float64, metric[6]) == 0.05
    peak = argmax(abs.(discrepancy))
    println((;
        name,
        original = lower(0),
        lower_1se = lower(1),
        lower_2se = lower(2),
        peak_di = (peak - 25) / 2,
        peak_gap = discrepancy[peak],
        peak_sum_se = eh[peak] + er[peak],
        flux_gap_original_scale = rms(hall .- flux) / jump,
        removed_square_fraction = 1 - sum(abs2, hall .- flux) / sum(abs2, discrepancy),
        cosine = sum(discrepancy .* change) / sqrt(sum(abs2, discrepancy) * sum(abs2, change)),
    ))
end

println((;
    julia = VERSION,
    threads = Threads.nthreads(),
    profiles_sha256 = bytes2hex(sha256(TABLE)),
))
foreach(compare, ("n_i", "Bz", "pe"))

# Check whether the mean flux and energy comparisons conceal large individual
# discrepancies or cancellations between positive and negative seed residuals.
function balances()
    lines = readlines(joinpath(RUN, "seeds.txt"))
    names = ("mass_flux", "magnetic_flux", "momentum_flux", "faraday_flux", "created_energy")
    all_samples = [Float64[] for _ in names]
    for family in ("base", "mesh", "steps", "markers", "births")
        samples = map(1:4) do seed
            row = only(filter(startswith("resistive $family seed=$seed "), lines))
            jumps, energy =
                match(r"jumps = \[([^\]]+)\], created_energy = ([^,]+)", row).captures
            [parse.(Float64, split(jumps, ", "))..., parse(Float64, energy)]
        end
        @assert all(x -> length(x) == 5 && all(isfinite, x), samples)
        for (i, name) in enumerate(names)
            values = getindex.(samples, i)
            id = "resistive_$(family)_$name"
            metric = only(filter(r -> first(r) == id, METRICS))
            @assert isapprox(mean(values), parse(Float64, metric[2]); rtol = 5e-13)
            @assert parse(Float64, metric[6]) == (i == 5 ? 0.02 : 0.05)
            append!(all_samples[i], values)
            family == "mesh" && println((; name, mesh_mean = mean(values), mesh = values))
        end
    end
    for (name, values) in zip(names, all_samples)
        println((; name, samples = length(values), range = extrema(values)))
    end
end

balances()
