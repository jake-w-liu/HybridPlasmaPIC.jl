# Time and memory of the open Hall shocks of case 41 until the time 1 or a given one.
#
#   julia --threads=1 --project=. benchmark/open_hall_shock.jl [END]
#
# Each line gives one setting of `validation/41_open_hall_shock`: seconds and allocated bytes of a
# step, ions at the end, the accepted level of the last step with its field stages, and the energy
# that the scheme created relative to the kinetic energy that entered. The times have no gate.
include(joinpath(@__DIR__, "..", "validation", "41_open_hall_shock", "shock.jl"))

function main(stop)
    # Compile every function first.
    for (kind, setting) in pairs(_OPEN_SHOCK_SETTINGS)
        _open_shock_history(kind, (; setting..., steps = 100); times = 1:1, seed = 1)
    end
    for (kind, setting) in pairs(_OPEN_SHOCK_SETTINGS)
        for (name, refined) in pairs(_open_shock_refinements(setting))
            run = @timed _open_shock_history(kind, refined; times = stop:stop, seed = 1)
            (; cost, created_energy) = run.value
            steps = stop * refined.steps
            println((;
                kind,
                name,
                step_seconds = round(cost.seconds / steps; sigdigits = 3),
                step_megabytes = round(run.bytes / steps / 1e6; sigdigits = 3),
                collection = round(run.gctime / run.time; sigdigits = 2),
                cost.ions,
                cost.level,
                cost.stages,
                created_energy = round(created_energy; sigdigits = 3),
            ))
            flush(stdout)
        end
    end
    return nothing
end

length(ARGS) <= 1 || error("Usage: open_hall_shock.jl [END]")
main(isempty(ARGS) ? 1 : parse(Int, ARGS[1]))
