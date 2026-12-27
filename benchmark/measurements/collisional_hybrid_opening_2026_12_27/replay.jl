# Recalculate the estimates directly from the recorded complex amplitudes.
# No particle simulation or binary checkpoint is needed.
using LinearAlgebra, Statistics

# The independent helical-mode generator has a unit guide field, species
# gyrofrequencies 1 and 1/2, charge fractions 1/3 and 2/3, and relative
# damping rate 1/2. Propagate one time unit at a time.
function reference()
    c = cos(π / 4)
    generator = ComplexF64[
        im im*c/3 im*2c/3
        im*c -im*(1-c^2/3)-0.4 im*2c^2/3+0.4
        im*c/2 im*c^2/6+0.1 -im*(1-2c^2/3)/2-0.1
    ]
    advance = exp(generator)
    state = ComplexF64[0, 1, 0]
    return map(1:8) do _
        state = advance * state
        first(state)
    end
end

function observations(file, name, start, steps)
    samples = Dict{Int,Vector{ComplexF64}}()
    results = Dict{String,Float64}()
    for line in eachline(joinpath(@__DIR__, file))
        if startswith(line, "(name = :$name, h = ")
            h = parse(Float64, match(r"h = ([^,]+)", line)[1])
            seed = parse(Int, match(r"seed = (\d+)", line)[1])
            @assert !haskey(samples, seed)
            @assert h == steps[cld(seed - start, 16)]
            values = match(r"amplitudes = ComplexF64\[(.+)\]", line)[1]
            samples[seed] = parse.(ComplexF64, split(values, ", "))
            @assert length(samples[seed]) == 8
        elseif startswith(line, "(\"hybrid_joined_boris_$(name)_")
            parts = split(line, ", ")
            metric = last(split(strip(parts[1], ['(', '"']), "_"))
            results[metric] = parse(Float64, parts[2])
        end
    end
    @assert length(samples) == 16length(steps)
    return samples, results
end

function estimate(deviations, scale)
    # Explicitly sum over unordered pairs. Case 48 uses a difference of squares.
    function logerror(indices)
        inner =
            sum(real(dot(deviations[i], deviations[j])) for i in indices for j in indices if i < j)
        return log2(inner / binomial(length(indices), 2) / scale) / 2
    end
    indices = eachindex(deviations)
    jackknife = [logerror(filter(!=(i), indices)) for i in indices]
    n = length(indices)
    return logerror(indices), (n - 1) * var(jackknife; corrected = false)
end

function check(file, name, start, steps, target)
    known = reference()
    samples, reported = observations(file, name, start, steps)
    levels = map(eachindex(steps)) do i
        seeds = start .+ 16(i - 1) .+ (1:16)
        estimate([samples[j] - known for j in seeds], sum(abs2, known))
    end
    (a, v), (b, w) = levels[end-1:end]
    order, uncertainty, error = a - b, sqrt(v + w), exp2(b)
    @assert abs(order - reported["order"]) < 1e-10
    @assert abs(uncertainty - reported["uncertainty"]) < 1e-10
    checks = (abs(order - target) <= (target == 2 ? 0.30 : 0.35), uncertainty <= 0.10)
    if target == 2
        @assert abs(error - reported["error"]) < 1e-10
        checks = (checks..., error <= 0.015)
    end
    println((; name, samples = length(samples), order, uncertainty, h = last(steps), error, checks))
    return all(checks)
end

all((
    check("two_sided.txt", :two_sided, 528, (1, 1 / 2, 1 / 4), 2),
    check("unequal.txt", :unequal, 576, (1 / 2, 1 / 4), 2),
    check("controls.txt", :one_sided, 480, (1 / 2, 1 / 4, 1 / 8), 1),
    check("controls.txt", :takizuka_abe, 608, (1 / 2, 1 / 4, 1 / 8), 1),
)) || error("a recorded Case 48 check missed its limit")
