# Repeat the Mach 10 run and extend the downstream region. See distance_contract.md.
module DownstreamDistance
include("gradient.jl")
const G = GradientExperiment
const H = G.H
Base.include(
    G,
    joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "boundary_controls.jl"),
)

function run(path)
    ispath(path) && error("results already exist")
    compression = 1600 / (215 + sqrt(215^2 + 3200))
    jump = H.rankine_hugoniot(H.MHDState(1.0, 10.0, 0.0, 1.0, 0.0, 1.0), 5 / 3)
    @assert abs(jump.X - compression) < 1e-13
    weight = (22 * compression + 8) / 20_000
    open(path, "w") do io
        println(
            io,
            "length\tcount\tseed\ttime\tovershoot\tpotential\treflected_fraction\teq7\tmagnetic\tpressure\tion_drift\tinlet_pe\toutlet_n\toutlet_ux",
        )
        for length_di in (30.0, 45.0, 60.0)
            particles = round(Int, ((length_di - 8) * compression + 8) / weight)
            for seed = 1:8
                data = NTuple{7,Float64}[]
                function observe(sample, sh, B2)
                    @assert sample == G._LEROY_MACH_SAMPLES[length(data)+1]
                    terms = G._leroy_potential_terms(sh, 10.0, B2)
                    push!(data, (terms..., sh.pe[end], sh.n[1], sh.ux[1]))
                end
                trial = @timed G._leroy_history(;
                    MA = 10.0,
                    eta_table = 1e-4 * 10 / 6,
                    seed,
                    length_di,
                    particles,
                    samples = G._LEROY_MACH_SAMPLES,
                    fixed_states = :zero_gradient,
                    observe,
                )
                @assert length(trial.value) == length(data) == 83
                for (t, row, extra) in zip(G._LEROY_MACH_SAMPLES, trial.value, data)
                    @assert all(isfinite, row) && all(isfinite, extra)
                    values = (length_di, particles, seed, t / 10, row..., extra...)
                    println(io, join(values, '\t'))
                end
                println((; length_di, seed, trial.time, trial.bytes, peak = Int(Sys.maxrss())))
                flush(io)
                flush(stdout)
            end
        end
    end
    println(G.evidence)
end

run(only(ARGS))
end
