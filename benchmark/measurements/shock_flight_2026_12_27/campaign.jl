# Focused controls from the published Case 25 driver. Each observation must
# reproduce the archived fixed-endpoint, remaining-drift trajectories.
using HybridPlasmaPIC, LinearAlgebra
const root = pkgdir(HybridPlasmaPIC)
include(joinpath(root, "validation", "25_leroy1982_perp_shock", "published.jl"))

function observe_campaign(name, MA, eta_table, samples)
    file = joinpath(
        root,
        "benchmark",
        "measurements",
        "shock_heating_2026_12_27",
        "control_$(name)_history.tsv",
    )
    rows = readlines(file)[2:end]
    @assert length(rows) == 8length(samples)
    histories = map(1:8) do seed
        trial = @timed _leroy_history(;
            MA,
            eta_table,
            seed,
            samples,
            fixed_states = :both,
            reinjection = :remaining_drift,
        )
        for (index, (t, triple)) in enumerate(zip(samples, trial.value))
            row = rows[(seed-1)*length(samples)+index]
            @assert isequal(parse.(Float64, split(row)), [seed, t / 10, triple...])
        end
        println((; name, seed, trial.time, trial.bytes, peak = Sys.maxrss()))
        flush(stdout)
        trial.value
    end
    means = _leroy_average(histories, samples)
    println((; name, observations = length(rows), means))
    return means
end

function run()
    @assert VERSION >= v"1.13"
    @assert Threads.nthreads() ==
            BLAS.get_num_threads() ==
            HybridPlasmaPIC.FFTW.get_num_threads() ==
            1
    println((; VERSION, cpu = Sys.CPU_NAME))
    main = observe_campaign("table1", 6.0, 1.2e-4, _LEROY_SAMPLES)
    M, reflected, potential = last(_LEROY_MACH)
    @assert M == 10
    high = observe_campaign("table4_MA_10", Float64(M), 1e-4 * M / 6, _LEROY_MACH_SAMPLES)
    checks = [
        ("Table 1 $label", q.value, target, limit) for
        (label, q, target, limit) in zip(_LEROY_NAMES, main, _LEROY_TABLE1...)
    ]
    for (k, (target, limit)) in ((2, potential), (3, reflected))
        push!(checks, ("Mach 10 $(_LEROY_NAMES[k])", high[k].value, target, limit + _LEROY_READING))
    end
    good = true
    for (name, value, target, limit) in checks
        pass = abs(value - target) <= limit
        println((; name, value, target, limit, pass))
        good &= pass
    end
    return good
end

BLAS.set_num_threads(1)
HybridPlasmaPIC.FFTW.set_num_threads(1)
exit(run() ? 0 : 1)
