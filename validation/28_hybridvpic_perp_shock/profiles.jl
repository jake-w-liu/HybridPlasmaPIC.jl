# Raw quantities are ordered to match shock_perp.cxx. Both codes use n₀=B₀=v_A=m_i=q_i=1.
const _SHOCK_RAW_COLUMNS =
    ("n_i", "Bx", "By", "Bz", "mx", "my", "mz", "Txx", "Tyy", "Tzz", "Txy", "Tyz", "Tzx", "pe")
const _SHOCK_PROFILE_COLUMNS = (
    "n_i",
    "Bx",
    "By",
    "Bz",
    "ux_shock",
    "uy",
    "uz",
    "Pxx",
    "Pyy",
    "Pzz",
    "Pxy",
    "Pyz",
    "Pzx",
    "pe",
)
const _SHOCK_PROFILE_LENGTH = length(_SHOCK_RAW_COLUMNS)
const _SHOCK_PROFILE_TIMES = 12:20
# Both codes. `markers` counts them per cell and `steps` in one inverse gyrofrequency.
const _SHOCK = (
    drift = 4.0,
    length = 100.0,
    η = 0.5,
    Te = 0.5,
    Ti = 0.5,
    γe = 5 / 3,
    markers = 400,
    steps = 200,
)
const _SHOCK_WINDOW = -12.0:0.5:12.0 # distances from the front in d_i
const _SHOCK_RAMP, _SHOCK_UPSTREAM = -1.0:0.25:4.0, 5.0:0.25:8.0
# The largest accepted differences. They were fixed before the first run.
const _SHOCK_LIMITS = (
    n_i = 0.05,
    Bz = 0.05,
    ux_shock = 0.05,
    uy = 0.05,
    pe = 0.05,
    Pxx = 0.10,
    Pyy = 0.10,
    Pzz = 0.10,
)
# In the perpendicular geometry these components have no prescribed jump of their own.
# Use the resolved jump of the same field or moment, in the same units, also for its tolerance.
const _SHOCK_CONTROL_SCALES =
    (Bx = :Bz, By = :Bz, uz = :ux_shock, Pxy = :Pxx, Pyz = :Pxx, Pzx = :Pxx)

struct _ShockProfileSnapshot
    time::Float64
    x::Vector{Float64}
    raw::Matrix{Float64}
end

# The provenance receipt verifies the files. Also bind each seed to one run on each mesh.
function _shock_plan(paths)
    files = Dict{Tuple{Int,Int},String}()
    for path in paths
        folder = basename(dirname(path))
        found = match(r"^nx(\d+)_seed(\d+)$", folder)
        isnothing(found) && error("Invalid Hybrid-VPIC run directory $folder")
        cells, seed = parse.(Int, found.captures)
        haskey(files, (cells, seed)) && error("Duplicate Hybrid-VPIC run $folder")
        files[cells, seed] = path
    end
    slots = collect(keys(files))
    resolutions = sort!(unique(first.(slots)))
    seeds = sort!(unique(last.(slots)))
    length(resolutions) == 2 || error("Case 28 needs two meshes")
    coarse, fine = resolutions
    0 < coarse && fine == 2coarse || error("Case 28 needs a twofold mesh refinement")
    length(seeds) == 4 && length(files) == length(seeds) * length(resolutions) ||
        error("Case 28 needs the same four seeds on both meshes")
    return (; files, resolutions, seeds)
end

function _read_vpic_shock_history(path, nx)
    nsteps, stride = 6000, 200  # fixed case-28 deck
    history = _ShockProfileSnapshot[]
    dx = _SHOCK.length / nx
    xnodes = collect(range(dx / 2; step = dx, length = nx))
    rows = 0
    for line in eachline(path)
        sample, offset = divrem(rows, nx)
        sample * stride <= nsteps || error("Unexpected extra Hybrid-VPIC profile data in $path")
        tokens = split(line)
        length(tokens) == 3 + _SHOCK_PROFILE_LENGTH ||
            error("Invalid Hybrid-VPIC profile record at $path:$(rows + 1)")
        step = parse(Int, tokens[1])
        t = parse(Float64, tokens[2])
        x = parse(Float64, tokens[3])
        step == sample * stride && t == step * Float64(0.005f0) && x == xnodes[offset+1] ||
            error("Unexpected Hybrid-VPIC profile coordinates at $path:$(rows + 1)")
        if offset == 0
            raw = Matrix{Float64}(undef, _SHOCK_PROFILE_LENGTH, nx)
            push!(history, _ShockProfileSnapshot(t, xnodes, raw))
        end
        raw = last(history).raw
        for j in axes(raw, 1)
            v = parse(Float64, tokens[j+3])
            isfinite(v) || error("Nonfinite Hybrid-VPIC profile value at $path:$(rows + 1)")
            raw[j, offset+1] = v
        end
        rows += 1
    end
    rows == nx * (nsteps ÷ stride + 1) || error("Incomplete Hybrid-VPIC profile history in $path")
    return history
end

function _local_shock_profile(t, sh, ps, half_dt)
    n = sh.s.n
    raw = zeros(Float64, _SHOCK_PROFILE_LENGTH, n)
    raw[4, :] .= sh.Bz
    raw[14, :] .= sh.pe
    moment_rows = (1, 5, 6, 7, 8, 9, 10, 11, 12, 13)
    for p in eachindex(ps.weight)
        a, b, wa, wb = HybridPlasmaPIC._cic_sbp(ps.x[1][p], sh.s.dx, n)
        # Center drift velocities on the snapshot as a diagnostic. The live leapfrog stays unchanged.
        ex = wa * sh.Ex[a] + wb * sh.Ex[b]
        ey = wa * sh.Ey[a] + wb * sh.Ey[b]
        bz = wa * sh.Bz[a] + wb * sh.Bz[b]
        vx, vy, vz =
            boris_kick(ps.v[1][p], ps.v[2][p], ps.v[3][p], ex, ey, 0.0, 0.0, 0.0, bz, 1.0, half_dt)
        moments = (1.0, vx, vy, vz, vx^2, vy^2, vz^2, vx * vy, vy * vz, vz * vx)
        w = ps.weight[p]
        for (i, shape) in ((a, wa), (b, wb))
            contribution = w * shape
            for k in eachindex(moments)
                j = moment_rows[k]
                raw[j, i] = muladd(contribution, moments[k], raw[j, i])
            end
        end
    end
    for i in axes(raw, 2)
        inv_volume = inv(sh.s.H[i])
        raw[1, i] *= inv_volume
        for j = 5:13
            raw[j, i] *= inv_volume
        end
    end
    all(isfinite, raw) || error("Nonfinite local perpendicular-shock profile at t=$t")
    return _ShockProfileSnapshot(t, copy(sh.x), raw)
end

function _shock_profile_front(profile::_ShockProfileSnapshot)
    x = profile.x
    bz = @view profile.raw[4, :]
    # Keep the wall and the upstream boundary out of the magnetic peak search.
    upstream = searchsortedfirst(x, 0.92 * last(x))
    from = searchsortedfirst(x, first(x) + 10.0)
    from < upstream < length(x) || error("Insufficient interior for alignment at t=$(profile.time)")
    level =
        (
            maximum(@view bz[from:(upstream-1)]) +
            sum(@view bz[upstream:end]) / (length(bz) - upstream + 1)
        ) / 2
    for i = (upstream-1):-1:from
        if bz[i] >= level > bz[i+1]
            return x[i] + (x[i+1] - x[i]) * (bz[i] - level) / (bz[i] - bz[i+1])
        end
    end
    error("No inward-facing magnetic front at t=$(profile.time)")
end

function _shock_profile_frame(history)
    t = [s.time for s in history]
    x = _shock_profile_front.(history)
    dt = t .- sum(t) / length(t)
    dx = x .- sum(x) / length(x)
    scale = sum(abs2, dt)
    scale > 0 || error("Distinct sample times are required for shock-frame velocity")
    speed = sum(dt .* dx) / scale
    return (; t, x, speed, front_rms = sqrt(sum(abs2, dx .- speed .* dt) / length(x)))
end

function _shock_frame_values(profile::_ShockProfileSnapshot, x, speed)
    i = searchsortedlast(profile.x, x)
    1 <= i < length(profile.x) ||
        error("Shock-aligned window exceeds sampled interior at t=$(profile.time)")
    fraction = (x - profile.x[i]) / (profile.x[i+1] - profile.x[i])
    values = ntuple(_SHOCK_PROFILE_LENGTH) do j
        a, b = profile.raw[j, i], profile.raw[j, i+1]
        muladd(fraction, b - a, a)
    end
    n, bx, by, bz, mx, my, mz, txx, tyy, tzz, txy, tyz, tzx, pe = values
    n > 0 && pe >= 0 || error("Unphysical density or electron pressure at t=$(profile.time), x=$x")
    ux, uy, uz = mx / n, my / n, mz / n
    pxx, pyy, pzz = muladd(-mx, ux, txx), muladd(-my, uy, tyy), muladd(-mz, uz, tzz)
    min(pxx, pyy, pzz) >= 0 || error("Negative diagonal ion pressure at t=$(profile.time), x=$x")
    pxy, pyz, pzx = muladd(-mx, uy, txy), muladd(-my, uz, tyz), muladd(-mz, ux, tzx)
    result = (n, bx, by, bz, ux - speed, uy, uz, pxx, pyy, pzz, pxy, pyz, pzx, pe)
    all(isfinite, result) || error("Nonfinite derived shock profile at t=$(profile.time), x=$x")
    return result
end

# The same shock in this package: a wall at x = 0 and plasma that enters at the other end.
# `changes` replace constants of the case.
function _local_shock_history(cells, seed; advance! = step_shock!, changes...)
    (; drift, η, Te, Ti, γe, markers, steps, length) = (; _SHOCK..., changes...)
    heat, box = sqrt(Ti), length
    sh = PerpShock(cells + 1, box; Te, γe, η, τ = drift, B0 = 1.0)
    count = markers * cells
    rng, ps = MersenneTwister(seed), ParticleSet{1,Float64}(count)
    for p = 1:count
        ps.x[1][p] = box * rand(rng)
        ps.v[1][p] = -drift + heat * randn(rng)
        ps.v[2][p], ps.v[3][p] = heat * randn(rng), heat * randn(rng)
        ps.id[p] = p
    end
    weight = shock_density_weight(1.0, box, count)
    ps.weight .= weight
    init_shock!(sh, ps)
    injector = ShockInjector(
        MersenneTwister(seed + 1000);
        n0 = 1.0,
        drift,
        vthi = heat,
        weight,
        first_id = count + 1,
    )
    # With 100 steps the reflected ions would cross more than one of the 1600 cells in a step.
    history = _ShockProfileSnapshot[]
    for t = 1:last(_SHOCK_PROFILE_TIMES)
        for _ = 1:steps
            advance!(sh, ps, 1 / steps; NB = 2, injector)
        end
        t in _SHOCK_PROFILE_TIMES &&
            push!(history, _local_shock_profile(Float64(t), sh, ps, 1 / 2steps))
    end
    return history
end

# Magnetic flux `ux*Bz` in the frame of the front and the slope of `Bz` at a distance from it.
function _shock_flux(profile, front, speed, distances)
    x, bz = profile.x, @view profile.raw[4, :]
    flux = @. (profile.raw[5, :] / profile.raw[1, :] - speed) * bz
    slope = zero(bz)
    for i = 2:(length(x)-1)
        slope[i] = (bz[i+1] - bz[i-1]) / (x[i+1] - x[i-1])
    end
    return map(distances) do distance
        i = searchsortedlast(x, front + distance)
        fraction = (front + distance - x[i]) / (x[i+1] - x[i])
        at(field) = muladd(fraction, field[i+1] - field[i], field[i])
        (at(flux), at(slope))
    end
end

# The mean of `ux*Bz - η*∂x(Bz)` is constant through a front that is steady on average. The fit of
# its two parts gives the resistivity that acted on the field, whatever a code was asked for.
function _shock_resistivity(history, frame)
    mean_flux(distances) =
        sum(zip(history, frame.x)) do (snapshot, front)
            stack(_shock_flux(snapshot, front, frame.speed, distances))
        end ./ length(history)
    ramp, ahead = mean_flux(_SHOCK_RAMP), mean_flux(_SHOCK_UPSTREAM)
    slope = @view ramp[2, :]
    change = @view(ramp[1, :]) .- sum(@view ahead[1, :]) / size(ahead, 2)
    return sum(slope .* change) / sum(abs2, slope)
end

# Time means of one run: the profiles in the frame of the front, its speed, the compression of
# the field behind it, the overshoot of the mean profile and the resistivity at the front.
function _shock_run(history; keep_series = false)
    frame = _shock_profile_frame(history)
    length(frame.t) == length(_SHOCK_PROFILE_TIMES) &&
        all(isapprox.(frame.t, _SHOCK_PROFILE_TIMES; rtol = eps(Float32))) ||
        error("Unexpected sample times $(frame.t)")
    profile = zeros(_SHOCK_PROFILE_LENGTH, length(_SHOCK_WINDOW))
    series = keep_series ? zeros(size(profile)..., length(history)) : nothing
    behind = 0.0
    for (j, (snapshot, front)) in enumerate(zip(history, frame.x))
        for (i, distance) in enumerate(_SHOCK_WINDOW)
            values = _shock_frame_values(snapshot, front + distance, frame.speed)
            profile[:, i] .+= values
            keep_series && (series[:, i, j] .= values)
        end
        # Away from the wall and from the overshoot.
        plateau = findall(x -> 5 < x < front - 8, snapshot.x)
        behind += sum(@view snapshot.raw[4, plateau]) / length(plateau)
    end
    profile ./= length(history)
    behind /= length(history)
    overshoot = maximum(@view profile[4, :]) / behind
    resistivity = _shock_resistivity(history, frame)
    run = (; profile, frame.speed, compression = behind, overshoot, resistivity, frame.front_rms)
    keep_series || return run
    # Each seed has its own mean at each distance. The nine samples share a trajectory.
    variance = zero(profile)
    for sample in eachslice(series; dims = 3)
        @. variance += (sample - profile)^2
    end
    temporal_rms = sqrt.(variance ./ length(history))
    return (; run..., series, frame, temporal_rms)
end

const _SHOCK_SCALARS = (:speed, :compression, :overshoot, :resistivity)
_shock_mean(v) = sum(v) / length(v)
_shock_error(v) = sqrt(sum(abs2, v .- _shock_mean(v)) / (length(v) * (length(v) - 1)))

# Means over the seeds and their standard errors.
function _shock_profile_summary(profiles)
    mean = _shock_mean(profiles)
    n = length(profiles)
    error = sqrt.(sum(x -> abs2.(x .- mean), profiles) ./ (n * (n - 1)))
    return (; mean, error)
end

function _shock_ensemble(runs)
    quantity(name) = [getfield(run, name) for run in runs]
    scalars = map(_SHOCK_SCALARS) do name
        v = quantity(name)
        name => (mean = _shock_mean(v), error = _shock_error(v))
    end
    return (; scalars..., profile = _shock_profile_summary(quantity(:profile)))
end

# Root mean square difference of two profiles over the window, relative to the change of the
# reference across the front, or to its largest value if the quantity vanishes on both sides.
function _shock_difference(name, a, b; statistic = :profile, relative_to = name, scale_from = b)
    k = findfirst(==(name), _SHOCK_PROFILE_COLUMNS)
    index = findfirst(==(relative_to), _SHOCK_PROFILE_COLUMNS)
    reference = @view scale_from.profile.mean[index, :]
    ends = count(<=(-10), _SHOCK_WINDOW)
    change = abs(_shock_mean(reference[1:ends]) - _shock_mean(reference[end-ends+1:end]))
    scale = relative_to in ("uy", "uz", "Pxy", "Pyz", "Pzx") ? maximum(abs, reference) : change
    left, right = getproperty(a, statistic).mean, getproperty(b, statistic).mean
    difference = @view(left[k, :]) .- @view(right[k, :])
    return sqrt(sum(abs2, difference) / length(difference)) / scale
end

function _write_shock_series(artifact_dir, id, code, cells, seed, run)
    rows = (
        (t, run.frame.x[j], run.speed, x, run.series[:, i, j]...) for
        (j, t) in enumerate(run.frame.t) for (i, x) in enumerate(_SHOCK_WINDOW)
    )
    return _write_csv(
        joinpath(artifact_dir, "$(id)_$(code)_nx$(cells)_seed$seed.csv"),
        ("time_Omega_ci", "front_di", "speed", "x_from_front_di", _SHOCK_PROFILE_COLUMNS...),
        rows,
    )
end

function _write_shock_rms(artifact_dir, id, ensembles)
    rows = (
        (code, cells, name, x, e.temporal_rms.mean[k, i], e.temporal_rms.error[k, i]) for
        ((code, cells), e) in ensembles for (k, name) in enumerate(_SHOCK_PROFILE_COLUMNS) for
        (i, x) in enumerate(_SHOCK_WINDOW)
    )
    return _write_csv(
        joinpath(artifact_dir, "$(id)_temporal_rms.csv"),
        ("code", "cells", "observable", "x_from_front_di", "mean_rms", "standard_error"),
        rows,
    )
end

function _write_shock_ensembles(artifact_dir, id, ensembles)
    profile_rows = (
        (code, cells, name, x, e.profile.mean[k, i], e.profile.error[k, i]) for
        ((code, cells), e) in ensembles for (k, name) in enumerate(_SHOCK_PROFILE_COLUMNS) for
        (i, x) in enumerate(_SHOCK_WINDOW)
    )
    _write_csv(
        joinpath(artifact_dir, "$(id)_profiles.csv"),
        ("code", "cells", "observable", "x_from_front_di", "mean", "standard_error"),
        profile_rows,
    )
    scalar_rows = (
        (code, cells, name, getfield(e, name).mean, getfield(e, name).error) for
        ((code, cells), e) in ensembles for name in _SHOCK_SCALARS
    )
    return _write_csv(
        joinpath(artifact_dir, "$(id)_scalars.csv"),
        ("code", "cells", "quantity", "mean", "standard_error"),
        scalar_rows,
    )
end
