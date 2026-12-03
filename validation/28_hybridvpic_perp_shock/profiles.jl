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

struct _ShockProfileSnapshot
    time::Float64
    x::Vector{Float64}
    raw::Matrix{Float64}
end

function _read_vpic_shock_history(path)
    nx, nsteps, stride = 200, 6000, 200  # fixed case-28 deck
    history = _ShockProfileSnapshot[]
    xnodes = collect(range(0.5; step = 1.0, length = nx))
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

function _write_shock_profile_comparison(artifact_dir, id, local_history, external_history)
    snapshots = (first(_SHOCK_PROFILE_TIMES)+1):(last(_SHOCK_PROFILE_TIMES)+1)
    external = @view external_history[snapshots]
    length(local_history) == length(external) ||
        error("Local run must provide one snapshot at every comparison time")
    local_frame = _shock_profile_frame(local_history)
    external_frame = _shock_profile_frame(external)
    for (j, t) in enumerate(_SHOCK_PROFILE_TIMES)
        isapprox(local_frame.t[j], t; rtol = eps(Float32), atol = 0.0) &&
            isapprox(external_frame.t[j], t; rtol = eps(Float32), atol = 0.0) ||
            error("Unexpected comparison cadence at t=$t")
    end

    samples = -12.0:0.5:12.0  # shared analysis grid in d_i
    nt = length(external)
    local_aligned = Array{Float64,3}(undef, _SHOCK_PROFILE_LENGTH, length(samples), nt)
    external_aligned = similar(local_aligned)
    for j = 1:nt, (i, distance) in enumerate(samples)
        local_aligned[:, i, j] .=
            _shock_frame_values(local_history[j], local_frame.x[j] + distance, local_frame.speed)
        external_aligned[:, i, j] .=
            _shock_frame_values(external[j], external_frame.x[j] + distance, external_frame.speed)
    end
    raw_rows = (
        (s.time, s.x[i], Tuple(@view s.raw[:, i])...) for s in local_history for
        i in eachindex(s.x)
    )
    _write_csv(
        joinpath(artifact_dir, "${id}_local_raw_profiles.csv"),
        ("time_Omega_ci", "x_di", _SHOCK_RAW_COLUMNS...),
        raw_rows,
    )

    aligned_rows = (
        (name, frame.t[j], x, Tuple(@view aligned[:, i, j])...) for (name, frame, aligned) in (
            ("local", local_frame, local_aligned),
            ("hybridvpic", external_frame, external_aligned),
        ) for j = 1:nt for (i, x) in enumerate(samples)
    )
    _write_csv(
        joinpath(artifact_dir, "${id}_aligned_profiles.csv"),
        ("code", "time_Omega_ci", "x_from_front_di", _SHOCK_PROFILE_COLUMNS...),
        aligned_rows,
    )

    front_rows = (
        (name, frame.t[j], frame.x[j], frame.speed, frame.front_rms) for
        (name, frame) in (("local", local_frame), ("hybridvpic", external_frame)) for j = 1:nt
    )
    _write_csv(
        joinpath(artifact_dir, "${id}_front_history.csv"),
        ("code", "time_Omega_ci", "x_front_di", "fitted_speed_vA", "position_fit_rms_di"),
        front_rows,
    )

    # Frame-paired temporal RMS discrepancy and each run's temporal sample deviation.
    summaries = Iterators.product(eachindex(samples), eachindex(_SHOCK_PROFILE_COLUMNS))
    summary_rows = map(summaries) do (i, k)
        la = @view local_aligned[k, i, :]
        ea = @view external_aligned[k, i, :]
        lm, em = sum(la) / nt, sum(ea) / nt
        ls, es =
            sqrt(sum(y -> (y - lm)^2, la) / (nt - 1)), sqrt(sum(y -> (y - em)^2, ea) / (nt - 1))
        rms = sqrt(sum(abs2, la .- ea) / nt)
        (samples[i], _SHOCK_PROFILE_COLUMNS[k], lm, ls, em, es, rms)
    end
    return _write_csv(
        joinpath(artifact_dir, "${id}_profile_summary.csv"),
        (
            "x_from_front_di",
            "observable",
            "local_mean",
            "local_std",
            "hybridvpic_mean",
            "hybridvpic_std",
            "paired_rms",
        ),
        summary_rows,
    )
end
