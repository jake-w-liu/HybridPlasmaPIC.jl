# The runs behind Tables 1, 2 and 4 of Leroy et al. (1982). See the README for differences in
# the numerical method and the separate comparison with prescribed boundary values.
#
# Lengths are in d_i = c/ω_pi, times in 1/Ω_ci, speeds in v_A, and n₁ = B₁ = 1. The paper gives
# the resistivity as η/4π in units of 1/ω_pi and ω_pi/Ω_ci = 7.8e3. The magnetic diffusivity in
# d_i²Ω_ci is therefore their product, which is 0.94 for Table 1.
#
# The paper lets the initial density rise linearly between the two uniform states, puts the
# front 8 d_i behind the inflow and fixes the downstream temperatures by β_i2 = β_i1.
using HybridPlasmaPIC, Random

const _LEROY_FREQUENCY_RATIO = 7.8e3
const _LEROY_SAMPLES = 20:96 # every 0.1/Ω_ci from 2 to 9.6, the interval of Figure 7
const _LEROY_MACH_SAMPLES = 20:102 # Figure 10, section 4c, p. 5088

# One run. Returns the time histories of the three quantities in Figure 7.
function _leroy_history(;
    MA,
    eta_table,
    seed,
    β = 1.0,
    dx = 0.15,
    length_di = 30.0,
    inflow_di = 8.0,
    particles = 20_000,
    κe = 0.02,
    foot = 1.0,
    dt = 0.005,
    samples = _LEROY_SAMPLES,
    fixed_states = :none,
    reinjection = :fixed_offset,
    observe = nothing,
)
    γ, η = 5 / 3, eta_table * _LEROY_FREQUENCY_RATIO
    Ti, Te = β / 2, β / 2
    jump = rankine_hugoniot(MHDState(1.0, MA, 0.0, Ti + Te, 0.0, 1.0), γ)
    n2 = jump.X
    Ti2 = β * n2 / 2 # β_i2 = 2 n₂ T_i2/B₂² with B₂ = n₂
    pe2 = jump.down.p - n2 * Ti2
    pe2 > 0 || error("the downstream electrons need a positive pressure")
    V2, heat2 = MA / n2, sqrt(Ti2)

    nodes = round(Int, length_di / dx) + 1
    sh = PerpShock(nodes, length_di; Te, γe = γ, η, τ = MA, B0 = 1.0, closure = :energy, κe)
    front = length_di - inflow_di
    share(x) = clamp(front + 0.5 - x, 0.0, 1.0) # 1 downstream, 0 upstream
    density(x) = 1 + (n2 - 1) * share(x)

    rng, ps = MersenneTwister(seed), ParticleSet{1,Float64}(particles)
    for p = 1:particles
        x = length_di * rand(rng)
        while n2 * rand(rng) > density(x)
            x = length_di * rand(rng)
        end
        heat = sqrt(Ti + (Ti2 - Ti) * share(x))
        ps.x[1][p] = x
        ps.v[1][p] = -MA / density(x) + heat * randn(rng)
        ps.v[2][p], ps.v[3][p] = heat * randn(rng), heat * randn(rng)
        ps.id[p] = p
    end
    ps.weight .= (front * n2 + inflow_di) / particles
    sh.Bz .= density.(sh.x)
    init_shock!(sh, ps)
    sh.pe .= Te .+ (pe2 - Te) .* share.(sh.x)
    compute_E!(sh)
    bc = LeroyBoundary(
        MersenneTwister(seed + 1000);
        V1 = MA,
        vthi = sqrt(Ti),
        V2,
        vth2 = heat2,
        B_down = n2,
        p_up = V2 / flux_per_density(V2, heat2),
        pe_down = pe2,
    )

    # Two field steps per particle step. The diffusion number of a field step stays below one.
    # At the Mach number 10 a few runs with steps of 0.01 become unstable.
    steps = ceil(Int, 0.1 / min(dt, dx^2 / 2η))
    history = NTuple{3,Float64}[]
    options = reinjection === :fixed_offset ? (;) : (; reinjection)
    for sample = 1:last(samples)
        for _ = 1:steps
            step_leroy_shock!(sh, ps, 0.1 / steps; NB = 2, bc, fixed_states, options...)
        end
        maximum(sh.Bz) < 10n2 || error("the run with MA = $MA and seed = $seed is unstable")
        if sample in samples
            push!(history, _leroy_quantities(sh, ps, MA, n2, foot))
            isnothing(observe) || observe(sample, sh, n2)
        end
    end
    return history
end

# B_max/B₂, 2eφ_max/(m_i V₁²) and the flux of the ions that move against the inflow, over n₁V₁.
# The paper places the front at the maximum of the potential. The flux is the mean over the
# first `foot` d_i ahead of it.
function _leroy_quantities(sh, ps, V1, B2, foot)
    x, Bz = sh.x, sh.Bz
    ramp = findlast(>((1 + B2) / 2), Bz)
    ramp === nothing && error("the magnetic ramp has left the box")
    potential = zeros(length(x))
    for i = length(x)-1:-1:1
        potential[i] = potential[i+1] + (sh.Ex[i] + sh.Ex[i+1]) / 2 * sh.s.dx
    end
    near = findall(<=(4), abs.(x .- x[ramp]))
    peak = near[argmax(potential[near])]
    0 < foot <= last(x) - x[peak] || error("Incomplete upstream interval for reflected flux")
    back = sum(eachindex(ps.weight)) do p
        ahead = x[peak] < ps.x[1][p] <= x[peak] + foot
        ahead ? ps.weight[p] * max(ps.v[1][p], 0.0) : 0.0
    end
    return (maximum(Bz[near]) / B2, 2 * potential[peak] / V1^2, back / foot / V1)
end

_leroy_mean(v) = sum(v) / length(v)
_leroy_deviation(v) = sqrt(sum(abs2, v .- _leroy_mean(v)) / (length(v) - 1))

# Mean over time and seeds, its standard error from the seeds, and the mean rms in time.
function _leroy_average(histories, samples = _LEROY_SAMPLES; columns = 3)
    length(histories) >= 2 || error("A standard error requires at least two seeds")
    for history in histories
        length(history) == length(samples) || error("Incomplete Leroy history")
        all(row -> length(row) == columns, history) || error("Incomplete Leroy observation")
        all(row -> all(isfinite, row), history) || error("Nonfinite Leroy history")
    end
    return ntuple(columns) do k
        means = [_leroy_mean(getindex.(h, k)) for h in histories]
        # RMS of the sampled interval. Only the estimate across independent seeds uses N - 1.
        spread = map(histories, means) do history, mean
            sqrt(sum(row -> abs2(row[k] - mean), history) / length(history))
        end
        error = _leroy_deviation(means) / sqrt(length(means))
        (; value = _leroy_mean(means), error, rms = _leroy_mean(spread))
    end
end

const _LEROY_NAMES = ("overshoot", "potential", "reflected_fraction")

function _write_leroy_histories(artifact_dir, run, histories, samples = _LEROY_SAMPLES)
    all(h -> length(h) == length(samples), histories) || error("Incomplete Leroy history")
    _write_csv(
        joinpath(artifact_dir, "25_leroy1982_$(run)_histories.csv"),
        ("seed", "time_Omega_ci", _LEROY_NAMES...),
        (
            (seed, t / 10, values...) for (seed, history) in enumerate(histories) for
            (t, values) in zip(samples, history)
        ),
    )
    if run == "table1"
        # Keep the original Figure 7 file, now from the exact run that entered the checks.
        _write_csv(
            joinpath(artifact_dir, "25_leroy1982_time_histories.csv"),
            ("time_Omega_ci", _LEROY_NAMES...),
            ((t / 10, values...) for (t, values) in zip(samples, first(histories))),
        )
    end
    return nothing
end

# Published values. The limits of Table 1 are its own rms deviations. Table 2 gives no deviation, so
# its limits are those of Table 1 plus half of the last printed digit.
const _LEROY_TABLE1 = ((1.26, 0.76, 0.137), (0.06, 0.06, 0.040))
const _LEROY_TABLE2 =
    ((3e-5, (1.4, 0.70, 0.20)), (1e-4, (1.3, 0.75, 0.15)), (6e-4, (1.0, 0.80, 0.10)))
const _LEROY_TABLE2_LIMITS = (0.11, 0.065, 0.045)
# The table has one more run, with 1.5, 0.55 and 0.23. Its cells of 0.15 d_i span 38 resistive
# lengths η/V₁, so its values depend on the numerical method. It is recorded with other cells.
const _LEROY_UNRESOLVED = 3e-6
# Mach number, reflected fraction of Table 4 and potential of Figure 10, both with the deviations
# that the bars of the figure show. They were measured on the page to 0.005, which adds to them.
const _LEROY_MACH = (
    (4, (0.053, 0.013), (0.723, 0.045)),
    (6, (0.13, 0.036), (0.738, 0.037)),
    (8, (0.18, 0.056), (0.702, 0.042)),
    (10, (0.21, 0.062), (0.657, 0.033)),
)
const _LEROY_READING = 0.005

function _leroy_published_rows(artifact_dir; fixed_states = :none, reinjection = :fixed_offset)
    rows, record = Any[], Any[]
    function summarize(run, histories, samples)
        average = _leroy_average(histories, samples)
        _write_leroy_histories(artifact_dir, run, histories, samples)
        for (name, q) in zip(_LEROY_NAMES, average)
            push!(record, (run, name, q.value, q.error, q.rms))
            println(rpad(run, 24), rpad(name, 20), q)
        end
        println(rpad(run, 24), "largest memory so far ", Sys.maxrss() ÷ 10^6, " MB")
        flush(stdout)
        # Every finished run is kept, whatever happens to the next one.
        _write_csv(
            joinpath(artifact_dir, "25_leroy1982_averages.csv"),
            ("run", "quantity", "mean", "standard_error", "rms_in_time"),
            record,
        )
        return average
    end
    function note(run; samples = _LEROY_SAMPLES, options...)
        # Each of the eight seeds owns its history. Join all workers even on failure.
        histories = Vector{Vector{NTuple{3,Float64}}}(undef, 8)
        Threads.@threads for seed in eachindex(histories)
            histories[seed] = _leroy_history(; seed, samples, fixed_states, reinjection, options...)
        end
        if samples == _LEROY_MACH_SAMPLES
            # Same trajectories as the old 2–9.6 comparison, without resampling.
            short = [h[1:length(_LEROY_SAMPLES)] for h in histories]
            summarize("short_$run", short, _LEROY_SAMPLES)
        end
        return summarize(run, histories, samples)
    end
    gate(name, value, published, limit) =
        push!(rows, (name, value, published, "absolute", abs(value - published), limit))

    main = note("table1"; MA = 6.0, eta_table = 1.2e-4)
    for (name, q, published, limit) in zip(_LEROY_NAMES, main, _LEROY_TABLE1...)
        gate("table1_$name", q.value, published, limit)
    end
    for (eta_table, published) in _LEROY_TABLE2
        average = note("table2_eta_$eta_table"; MA = 6.0, eta_table)
        for (name, q, value, limit) in zip(_LEROY_NAMES, average, published, _LEROY_TABLE2_LIMITS)
            gate("table2_eta_$(eta_table)_$name", q.value, value, limit)
        end
    end
    # The resistivity grows with the Mach number, so that the resistive length stays the same.
    for (MA, reflected, potential) in _LEROY_MACH
        average = note(
            "table4_MA_$MA";
            MA = Float64(MA),
            eta_table = 1e-4 * MA / 6,
            samples = _LEROY_MACH_SAMPLES,
        )
        for (k, (published, deviation)) in ((3, reflected), (2, potential))
            name = "table4_MA_$(MA)_$(_LEROY_NAMES[k])"
            gate(name, average[k].value, published, deviation + _LEROY_READING)
        end
    end
    for (name, change) in (
        "" => (;),
        "_double_cell" => (; dx = 0.3, particles = 10_000),
        "_half_cell" => (; dx = 0.075, particles = 40_000),
    )
        run = "table2_eta_$_LEROY_UNRESOLVED$name"
        note(run; MA = 6.0, eta_table = _LEROY_UNRESOLVED, change...)
    end
    # What the numerical choices change in the run of Table 1.
    for (name, change) in (
        "half_step" => (; dt = 0.0025),
        "half_cell" => (; dx = 0.075, particles = 40_000),
        "four_times_the_ions" => (; particles = 80_000),
        "longer_box" => (; length_di = 45.0, inflow_di = 12.0, particles = 30_000),
        "no_heat_diffusion" => (; κe = 0.0),
        "more_heat_diffusion" => (; κe = 0.1),
        "foot_0.5" => (; foot = 0.5),
        "foot_2" => (; foot = 2.0),
    )
        note(name; MA = 6.0, eta_table = 1.2e-4, change...)
    end
    return rows
end
