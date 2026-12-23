# The plasma of case 40 in this package, and the quantities that are compared with WarpX.
#
# Units: electron mass and charge, ε₀ = 1, density 1 and electron temperature 1, so that lengths
# are Debye lengths and times inverse plasma frequencies.

const _SLAB = (width = 24.0, light = 16.0, ion_mass = 25.0, wave = 0.5, duration = 60.0)
const _SLAB_BINS = 24
const _SLAB_SAMPLE = 1 / 4 # time between two rows of a history
const _SLAB_WINDOW = 2.0 # averages before each of these times
const _SLAB_TIMES = (20.0, 40.0, 60.0)
const _SLAB_COLUMNS = (
    "time",
    "wave",
    "potential",
    "electrons",
    "ions",
    "electron_temperature",
    ("$(name)_$i" for name in ("electron_density", "ion_density") for i = 1:_SLAB_BINS)...,
)

# Largest accepted differences between the codes. They were fixed before the first run.
const _SLAB_LIMITS = (
    electrons = 0.02, # part of the electrons that is left
    ions = 0.02,
    potential = 0.1, # electron temperatures
    electron_temperature = 0.05,
    ion_density = 0.04, # root mean square over the slab
    frequency = 0.01, # relative
    amplitude = 0.05, # in units of the opening wave
)

function _slab_species(count, ion_mass, rng)
    return map(((-1.0, 1.0), (1.0, ion_mass))) do (q, m)
        ps = ParticleSet{1,Float64}(count; q, m)
        for p = 1:count
            ps.x[1][p] = _SLAB.width * (p - 1 / 2) / count
            foreach(v -> v[p] = randn(rng) / sqrt(m), ps.v)
        end
        ps.weight .= _SLAB.width / count
        ps.id .= (q > 0 ? count : 0) .+ (1:count)
        ps
    end
end

function _slab_row(st, species)
    n = st.g.n[1]
    dx, half = _SLAB.width / n, n ÷ 2
    normal, across = st.fields.E[1], st.fields.E[2]
    wave = 2 / n * sum(across[i+1] * sinpi(i / n) for i = 1:(n-1))
    potential = (sum(@view normal[(half+1):n]) - sum(@view normal[1:half])) * dx / 2
    densities = map(species) do ps
        density = zeros(_SLAB_BINS)
        for (x, w) in zip(ps.x[1], ps.weight)
            density[min(_SLAB_BINS, 1 + floor(Int, x / _SLAB.width * _SLAB_BINS))] += w
        end
        density .* (_SLAB_BINS / _SLAB.width)
    end
    electrons, ions = species
    left(ps) = sum(ps.weight) / _SLAB.width
    v = electrons.v[1]
    drift = sum(v) / length(v)
    temperature = sum(x -> (x - drift)^2, v) / length(v)
    return Float64[
        st.time[],
        wave,
        potential,
        left(electrons),
        left(ions),
        temperature,
        densities[1]...,
        densities[2]...,
    ]
end

function _slab_history(cells, markers_per_cell, seed; ion_mass = _SLAB.ion_mass)
    n, dx = cells, _SLAB.width / cells
    st = YeeElectromagneticPIC(
        YeeGrid((n,), (_SLAB.width,));
        shape = YeeTriangularCloud(dx),
        c = _SLAB.light,
        particle_boundary = :open,
        max_drift_captures = 256,
    )
    for i = 1:(n-1)
        st.fields.E[2][i+1] = _SLAB.wave * sinpi(i / n)
    end
    species = collect(_slab_species(cells * markers_per_cell, ion_mass, Xoshiro(seed)))
    init!(st, species)
    per_time = _slab_steps_per_time(cells)
    stride = round(Int, per_time * _SLAB_SAMPLE)
    rows = [_slab_row(st, species)]
    start = time()
    for _ = 1:round(Int, _SLAB.duration / _SLAB_SAMPLE)
        foreach(_ -> step!(st, species, 1 / per_time), 1:stride)
        push!(rows, _slab_row(st, species))
        if iszero(mod(length(rows) - 1, 40))
            memory = round(Sys.maxrss() / 2^30; digits = 1)
            println(
                "cells $cells seed $seed ion mass $ion_mass: time $(st.time[]), ",
                "$(round(Int, time() - start)) s, at most $memory GiB in this process",
            )
            flush(stdout)
        end
    end
    return permutedims(reduce(hcat, rows))
end

# Light crosses half a cell in one step.
_slab_steps_per_time(cells) = round(Int, 2 * _SLAB.light * cells / _SLAB.width)

function _read_slab_history(path)
    lines = readlines(path)
    Tuple(split(first(lines), ',')) == _SLAB_COLUMNS || error("unexpected columns in $path")
    rows = [parse.(Float64, split(line, ',')) for line in lines[2:end]]
    times = 0:_SLAB_SAMPLE:_SLAB.duration
    length(rows) == length(times) && all(row -> length(row) == length(_SLAB_COLUMNS), rows) ||
        error("incomplete WarpX history in $path")
    history = permutedims(reduce(hcat, rows))
    all(isfinite, history) || error("WarpX history with invalid numbers in $path")
    isapprox(history[:, 1], times; atol = 1e-6, norm = v -> maximum(abs, v)) ||
        error("unexpected times in $path")
    return history
end

# Frequency and amplitude of the sinusoid closest to the samples.
function _slab_sinusoid(times, values)
    best = (residual = Inf, frequency = NaN, amplitude = NaN)
    center = sum(times) / length(times)
    for frequency = 1.8:0.0005:2.8
        c, s = cos.(frequency .* (times .- center)), sin.(frequency .* (times .- center))
        a, b = hcat(c, s) \ values
        residual = sum(abs2, values .- a .* c .- b .* s)
        residual < best.residual && (best = (; residual, frequency, amplitude = hypot(a, b)))
    end
    return best
end

# What is compared: one number or one profile per quantity and time.
function _slab_observables(history)
    times = @view history[:, 1]
    column(name) = @view history[:, findfirst(==(name), _SLAB_COLUMNS)]
    result = Pair{Tuple{Symbol,Float64},Vector{Float64}}[]
    for time in _SLAB_TIMES
        window = findall(t -> time - _SLAB_WINDOW - 1e-6 <= t <= time + 1e-6, times)
        mean(values) = sum(values[window]) / length(window)
        for name in (:electrons, :ions, :potential, :electron_temperature)
            push!(result, (name, time) => [mean(column(String(name)))])
        end
        density = [mean(column("ion_density_$i")) for i = 1:_SLAB_BINS]
        # The two halves of the slab are equivalent.
        push!(result, (:ion_density, time) => (density.+reverse(density))[1:(_SLAB_BINS÷2)] ./ 2)
    end
    for time in (first(_SLAB_TIMES), last(_SLAB_TIMES))
        window = findall(t -> time - 20 - 1e-6 <= t <= time + 1e-6, times)
        fit = _slab_sinusoid(times[window], column("wave")[window])
        push!(result, (:frequency, time) => [fit.frequency])
        push!(result, (:amplitude, time) => [fit.amplitude / _SLAB.wave])
    end
    return result
end

# Means over the seeds and their standard errors.
function _slab_ensemble(histories)
    runs = map(_slab_observables, histories)
    count = length(runs)
    return map(eachindex(first(runs))) do k
        values = [last(run[k]) for run in runs]
        mean = sum(values) / count
        error = sqrt.(sum(v -> abs2.(v .- mean), values) ./ (count * (count - 1)))
        first(first(runs)[k]) => (; mean, error)
    end
end

_slab_rms(v) = sqrt(sum(abs2, v) / length(v))

# Differences of two lists of observables in units of their limits.
function _slab_differences(a, b)
    return map(a, b) do (key, x), (other, y)
        key == other || error("the lists of observables differ")
        name = first(key)
        scale = name === :frequency ? first(y) : 1.0
        difference = _slab_rms(x .- y) / scale
        (; name, time = last(key), difference, limit = _SLAB_LIMITS[name])
    end
end
