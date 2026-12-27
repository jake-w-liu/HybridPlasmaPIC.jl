# Repeat the uninterrupted step measurements for both flagged cases and
# all three warm targets. Check identical outputs against the first run.
using HybridPlasmaPIC, FFTW, Serialization
const H = HybridPlasmaPIC
const script = read(joinpath(pwd(), "benchmark", "ionizing_electrostatic.jl"), String)
include_string(Main, first(split(script, "function measure(name, directory)")), "reaction_setup.jl")
include("../../source_restart.jl")

function repeat_steps(name, directory)
    path = joinpath(directory, String(name))
    expected, report, after = deserialize.((path, path * ".diagnostics", path * ".next"))
    for batch = 0:3
        run = build(name)
        step!(run..., STEP)
        for k = 1:SAMPLES
            sample = @timed step!(run..., STEP)
            if batch > 0
                row = (name, batch, k, 1e3 * sample.time, sample.bytes, 1e3 * sample.gctime)
                println(join(row, '\t'))
            end
        end
        @assert same(expected, H._checkpoint_state(run...))
        @assert same(report, electrostatic_diagnostics(run...))
        step!(run..., STEP)
        @assert same(after, H._checkpoint_state(run...))
    end
    flush(stdout)
end

println("name\tbatch\tstep_after_warmup\tms\tbytes\tgc_ms")
for name in (:gas, :moving_cells, :warm_gas, :warm_cells, :moving_warm_cells)
    repeat_steps(name, only(ARGS))
end
