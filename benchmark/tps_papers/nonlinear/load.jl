using HybridPlasmaPIC: TPSNonlinear as NL, TPSOnset
using LinearAlgebra
using TOML, SHA

const CASES = (
    reference = ("history", "standard", 16385, 8, 400.0, 0.8, 1.0, 1.0),
    positive_history = ("history", "positive", 16385, 8, 400.0, 0.8, 1.0, 1.0),
    prepared_history = ("history", "fresh_positive", 16385, 8, 400.0, 0.8, 1.0, 1.0),
    prepared_reset = ("reset", "fresh_positive", 16385, 8, 400.0, 0.8, 1.0, 1.0),
    positive_reset = ("reset", "positive", 16385, 8, 400.0, 0.8, 1.0, 1.0),
    half_amplitude = ("history", "standard", 16385, 8, 400.0, 0.8, 1.0, 0.5),
    time = ("history", "standard", 16385, 8, 200.0, 0.4, 1.0, 1.0),
    grid = ("history", "fine", 32769, 8, 400.0, 0.8, 1.0, 1.0),
    harmonics = ("history", "standard", 16385, 12, 400.0, 0.8, 1.0, 1.0),
    diffusion2 = ("history", "standard", 16385, 8, 400.0, 0.8, 2.0, 1.0),
)

function wave_background(hist, d)
    record(s) = (
        counts = hist[s*"_counts"],
        edges = hist[s*"_edges"],
        count = hist["N"*s],
        mean = hist[s*"_parallel_mean"],
        variance = hist[s*"_parallel_variance"],
    )
    return TPSOnset.frozen_state(
        hist["t"],
        hist["ne"],
        hist["ni"],
        hist["nref"],
        d["bath_proton_mass_ratio"],
        record("e"),
        record("i"),
    )
end

function wave_mirror(d, nenergy)
    TPSOnset.ReflectedBeam(;
        rise = d["rise"],
        cutoff = d["cutoff"],
        fall = d["fall"],
        amplitude = d["amplitude"],
        mirror_ratio = d["mirror_ratio"],
        length_m = d["length_m"],
        v0_m_s = d["v0_m_s"],
        nu_s_inv = d["nu_s_inv"],
        emin_kev = d["emin_kev"],
        emax_kev = d["emax_kev"],
        number_flux_index = d["number_flux_index"],
        nenergy,
    )
end

function wave_profile(v, mix, density)
    return [
        density / (mix.sigma * sqrt(2pi)) * sum(
            mix.weights[k] * exp(-0.5 * ((x - mix.centers[k]) / mix.sigma)^2) for
            k in eachindex(mix.weights)
        ) for x in v
    ]
end

function wave_beam_table(b, d, bt, vb, wt, getknots)
    return mapreduce(hcat, eachindex(bt)) do j
        knots = getknots(j)
        values = [NL.response_marginal(b, x, bt[j] - d["cutoff"]) for x in knots]
        NL.weighted_derivative(knots, values, vb, wt)
    end
end

function load_case(path, case; expected_input_sha = nothing)
    branch, seed, N, H, dt, cfl, mult, amp = getproperty(CASES, Symbol(case))
    manifest = read(joinpath(path, "inputs.toml"))
    input_sha = bytes2hex(sha256(manifest))
    input_sha == strip(read(joinpath(path, "inputs.sha256"), String)) ||
        error("changed decoded input manifest")
    raw = TOML.parse(String(manifest))
    prepared = seed == "fresh_positive"
    if prepared
        input_sha == expected_input_sha || error("trusted prepared input digest required")
        (raw["schema"], raw["particle_seed"], raw["histogram"]["nref"], raw["amplitude"]) ==
        ("tps-prepared-wave-input-v1", 744, 200000, 5e-9) || error("wrong prepared-wave recipe")
    else
        raw["schema"] == "tps-nonlinear-primary-v1" || error("wrong supplied input schema")
    end
    (raw["branch"], raw["seed"]) == (branch, seed) || error("case/input mismatch")
    Base.ENDIAN_BOM == 0x04030201 || error("bridge expects a little-endian host")
    function arr(k, T = Float64)
        meta = raw["arrays"][k]
        buf = read(joinpath(path, k * ".bin"))
        bytes2hex(sha256(buf)) == meta["sha256"] || error("changed array $k")
        val = copy(reshape(reinterpret(T, buf), meta["julia_shape"]...))
        all(isfinite, val) || error("nonfinite $k")
        return val
    end
    hist = raw["histogram"]
    d = raw["driver"]
    state = wave_background(hist, d)
    seed_time = 160.1125
    corner = d["cutoff"] + d["fall"]
    stop = 160.155
    wf = 0.0385
    state.t == seed_time && seed_time < corner < stop || error("wrong interval")
    b = wave_mirror(d, 64)
    qmin = TPSOnset.speed_ratio(b.emin, b.beta0)
    seed_time - b.delay_scale * b.muc / (qmin * (1 - b.muc^2)) >= d["rise"] ||
        error("source still samples rise")
    nu = d["nu_s_inv"] / d["omega_pe_s_inv"]
    ts = sort!(unique!([collect(range(seed_time, stop; length = 1001)); corner]))
    pitch = NL.LegendreRule(64)
    b160 = wave_mirror(d, 160)
    moments = [NL.source_moments(b160, t - d["cutoff"], pitch) for t in ts]
    current = getproperty.(moments, :current)
    density = state.ne .- (getproperty.(moments, :density) .- moments[1].density)
    bt = arr("times")
    vb = arr("b_v")
    wt = arr("weights")
    table = wave_beam_table(b, d, bt, vb, wt, j -> arr("knots$j"))
    first(bt) == seed_time &&
        last(bt) >= stop &&
        all(diff(bt) .> 0) &&
        all(diff(density) .>= -1e-13) &&
        maximum(abs, vec(sum(table, dims = 1))) < 1e-12 || error("invalid source table")
    var = [[hist[s*"_cov"][j][j] for j = 1:3] for s in ("e", "i")]
    drifts = (hist["e_parallel_mean"], hist["i_parallel_mean"])
    dens = (state.ne, state.ni)
    masses = (1.0, state.mass_ratio)
    pt = (sum(var[1][1:2]) / 2, sum(var[2][1:2]) / 2)
    D = [
        nu * mult / masses[s]^2 * sum(
            dens[t] * NL.projected_diffusion(pt[s] + pt[t], var[t][3], wf - drifts[t]) for t = 1:2
        ) for s = 1:2
    ]
    θ = 2sum(var[1]) / 3
    function extend_modes(g)
        n, h = size(g)
        h == 4 || error("expected four seeded harmonics")
        return hcat(amp .* g, zeros(ComplexF64, n, H - h))
    end
    ss = NL.Population[]
    for (i, (s, mix, V)) in enumerate(zip(("e", "i"), (state.electron, state.ion), (12.0, 0.15)))
        v = arr(s * "_v")
        length(v) == N && (v[1], v[end]) == (-V, V) || error("incorrect velocity grid")
        f = wave_profile(v, mix, dens[i])
        push!(
            ss,
            NL.Population(
                v,
                (-1.0, 1.0)[i],
                masses[i],
                D[i],
                f,
                extend_modes(arr(s * "_modes", ComplexF64)),
            ),
        )
    end
    k = arr("k")
    k ≈ 0.04 .* (1:4) && arr("E", ComplexF64) ≈ raw["amplitude"] .* cis.(0.7 .* (0:3)) ||
        error("seed convention mismatch")
    E = [amp .* arr("E", ComplexF64); zeros(ComplexF64, H - 4)]
    m = NL.WaveState(ss, 0.04, wf, E, vb, extend_modes(arr("b_modes", ComplexF64)))
    maximum(abs, NL.gauss(m)) < 1e-16 || error("inconsistent seed charge")
    initial_bounds = [NL.positivity(s.f, s.g) for s in ss]
    all(>=(-2e-12), initial_bounds) &&
        (!(seed in ("positive", "fresh_positive")) || all(>=(0), initial_bounds)) ||
        error("inadmissible prescribed seed")
    thermal = exp.(-ss[1].v .^ 2 ./ θ)
    thermal ./= sum(thermal) * ss[1].dv
    return (;
        m,
        dt,
        cfl,
        nu,
        corner,
        stop,
        seed_time,
        ts,
        current,
        density,
        bt,
        table,
        thermal,
        initial_bounds,
        θ,
        D,
        input_sha,
        field_unit = d["field_unit_V_m"],
        work_unit = d["density_m3"] * 2 * 1.380649e-23 * d["temperature_K"],
    )
end

function bracket(times, t)
    first(times) <= t <= last(times) ||
        throw(ArgumentError("interpolation outside pinned source clock"))
    j = min(searchsortedlast(times, t), length(times) - 1)
    return j, (t - times[j]) / (times[j+1] - times[j])
end
function interpolate(times, x, t)
    j, u = bracket(times, t)
    return (1 - u) * x[j] + u * x[j+1]
end
