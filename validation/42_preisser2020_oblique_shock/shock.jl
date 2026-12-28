# The oblique shock of Preisser et al. (2020) in the open Hall model, and its mean profiles.
#
# Protons and He++ stream against the reflecting wall at x = 0 with 3.3 Alfvén speeds. The field
# lies in the plane at 65 degrees to the normal. Lengths are ion inertial lengths, times inverse
# gyrofrequencies, and the inflow has a field and a total number density of one.
using HybridPlasmaPIC, Random
include("reductions.jl")

const _OBLIQUE_SHOCK = (
    angle = 65.0,
    drift = 3.3,
    # At unit density β = 2mσ² gives 0.5 for protons and 2 for He++ at equal velocity spread.
    proton_spread = 0.5,
    # Assume equal widths for both species, as suggested by the published distributions.
    helium_spread = 0.5,
    electron_pressure = 0.25,
    length = 80.0,
)
# The published front moves steadily from the time 20 on. Its output has this spacing.
const _OBLIQUE_TIMES = 20.0:2.5:40.0
# Distances from the front, negative behind it, on the published cells.
const _OBLIQUE_WINDOW = -15.0:0.5:5.0

# The share of He++ in the number density, the markers of both species in a cell of the inflow, and
# the steps in one inverse gyrofrequency.
const _OBLIQUE_BASE =
    (fraction = 0.01, cell = 0.5, width = 16.0, protons = 64, helium = 16, steps = 100)

function _oblique_shock_model(
    (; fraction, cell, width, protons, helium, steps),
    seed;
    pressure_force = :pressure_gradient,
)
    (; angle, drift, proton_spread, helium_spread, electron_pressure, length) = _OBLIQUE_SHOCK
    # Each marker represents a share of cell². Rounding the counts would change the density.
    cell > 0 && width > 0 && isinteger(length / cell) && isinteger(width / cell) ||
        throw(ArgumentError("the box must contain whole square cells"))
    cells = (Int(length / cell), Int(width / cell))
    steps isa Integer && steps > 0 && all(t -> isinteger(t * steps), _OBLIQUE_TIMES) ||
        throw(ArgumentError("the fixed step must reach every published output time"))
    op = MixedShockOperators((cells[1] + 1, cells[2]), (length, width))
    rng, closed = Xoshiro(seed), OpenHallReservoir(1.0, -1.0, 0.0)
    ions = (
        (q = 1.0, m = 1.0, density = 1 - fraction, spread = proton_spread, markers = protons),
        (q = 2.0, m = 4.0, density = fraction, spread = helium_spread, markers = helium),
    )
    species = map(enumerate(ions)) do (s, (; q, m, density, spread, markers))
        ps = ParticleSet{2,Float64}(markers * prod(cells); q, m)
        for p in eachindex(ps.weight)
            ps.x[1][p], ps.x[2][p] = length * rand(rng), width * rand(rng)
            ps.v[1][p] = -drift + spread * randn(rng)
            ps.v[2][p], ps.v[3][p] = spread * randn(rng), spread * randn(rng)
        end
        ps.weight .= density * cell^2 / markers
        ps.id .= global_particle_id.(eachindex(ps.id); species = s - 1)
        ps
    end
    sources = map(collect(ions)) do (; density, spread, markers)
        weight, tangent_spread = density * cell^2 / markers, (spread, spread)
        (closed, OpenHallReservoir(density, drift, spread; tangent_spread, weight))
    end
    # More than all ions that enter until the last profile.
    most = ceil(Int, 1.5 * drift * last(_OBLIQUE_TIMES) * width / cell^2 * (protons + helium))
    field = (cosd(angle), sind(angle), 0.0)
    st = OpenHallHybrid(
        op,
        HybridModel(PolytropicElectrons(electron_pressure, 1.0, 5 / 3)),
        species,
        sources;
        pressure_force,
        rng = Xoshiro(seed + 1000),
        ion_boundary = (:specular, :absorbing),
        targets = (field[2:3], field[2:3]),
        B = map(b -> fill(b, op.n), field),
        normal_field = field[1],
        # The noise of the ions is far larger than this error of a step.
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = most,
        max_particles = (protons + helium) * prod(cells) + most,
        max_draws = 100 * most,
    )
    return init!(st, species), species
end

# The means over y of |B| and of the number density of both species.
function _oblique_shock_profile(time, st, species)
    op, (nodes, rows) = st.op, st.op.n
    B = vec(sum(sqrt.(sum(b -> b .^ 2, st.fields.B)); dims = 2)) ./ rows
    protons, helium = map(species) do ps
        n = zeros(nodes)
        for p in eachindex(ps.weight)
            a, b, wa, wb = HybridPlasmaPIC._cic_sbp(ps.x[1][p], op.dx[1], nodes)
            n[a] += ps.weight[p] * wa / (op.sbp.H[a] * op.L[2])
            n[b] += ps.weight[p] * wb / (op.sbp.H[b] * op.L[2])
        end
        n
    end
    return (; time, x = copy(op.coordinates[1]), B, protons, helium)
end

# Calls `report(time, seconds)` after each profile.
function _oblique_shock_history(report, setting; seed = 1, pressure_force = :pressure_gradient)
    st, species = _oblique_shock_model(setting, seed; pressure_force)
    history, done, start = Any[], 0, time_ns()
    elapsed() = (time_ns() - start) / 1e9
    for time in _OBLIQUE_TIMES
        while done < Int(time * setting.steps)
            step!(st, species, 1 / setting.steps)
            done += 1
        end
        push!(history, _oblique_shock_profile(time, st, species))
        report(time, elapsed())
    end
    r = st.last_report
    ions = sum(ps -> length(ps.weight), species)
    return identity.(history), (; seconds = elapsed(), ions, r.level, stages = r.rhs_evaluations)
end

# Where |B|, seen from the inflow, first reaches the middle between the inflow and the peak.
function _oblique_front((; time, x, B))
    interior = findall(>(5), x)
    peak = maximum(@view B[interior])
    isfinite(peak) && peak > 1 || error("no finite field compression at the time $time")
    middle = (1 + peak) / 2
    i = findlast(>=(middle), B)
    i == length(x) && error("the field at the inflow boundary is compressed at the time $time")
    return x[i] + (B[i] - middle) / (B[i] - B[i+1]) * (x[i+1] - x[i])
end

# The values of one profile at the distances of the window from the front.
function _oblique_window(x, values, front)
    length(values) == length(x) || throw(DimensionMismatch("one value is required at each node"))
    return map(_OBLIQUE_WINDOW) do distance
        point = front + distance
        point == last(x) && return last(values)
        i = searchsortedlast(x, point)
        1 <= i < length(x) || error("the window around the front at $front leaves the box")
        values[i] + (point - x[i]) / (x[i+1] - x[i]) * (values[i+1] - values[i])
    end
end

# The speed of the front, the mean field well behind it, and mean profiles in its frame.
function _oblique_means(history)
    length(history) >= 2 || error("front speed requires at least two distinct times")
    names = keys(first(history))[3:end]
    times = [s.time for s in history]
    allunique(times) && all(isfinite, times) || error("front fits require finite, distinct times")
    fronts = _oblique_front.(history)
    mean(v) = sum(v) / length(v)
    dt = times .- mean(times)
    span = sum(abs2, dt)
    isfinite(span) && span > 0 || error("front speed requires at least two distinct times")
    speed = sum(dt .* fronts) / span
    scatter = sqrt(mean(abs2.(fronts .- mean(fronts) .- speed .* dt)))
    profiles = map(NamedTuple{Tuple(names)}(names)) do name
        mean([_oblique_window(s.x, s[name], front) for (s, front) in zip(history, fronts)])
    end
    # Away from the wall and from the oscillations behind the front.
    behind = _oblique_scalar_mean([
        _oblique_scalar_mean(s.B[5 .< s.x .< front - 8]) for (s, front) in zip(history, fronts)
    ])
    return (; speed, scatter, behind, peak = maximum(profiles.B), profiles)
end
