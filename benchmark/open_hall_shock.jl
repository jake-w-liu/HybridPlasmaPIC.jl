# Time and memory of the open Hall shocks of cases 41 and 45 until the time 1 or a given one.
#
#   julia --threads=1 --project=. benchmark/open_hall_shock.jl [END [KIND NAME]]
#
# Each line gives one setting of `validation/41_open_hall_shock`: seconds and allocated bytes of a
# step, ions at the end, the accepted level of the last step with its field stages, and the energy
# that the scheme created relative to the kinetic energy that entered. The times have no gate.
# With a kind and a name, such as `hall mesh`, only this setting runs. Then every whole time gets a
# line with the memory of the model and of the process, and a sampled profile of the source lines
# follows.
using Profile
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

# Follow one setting. The first whole time compiles every function.
function follow(stop, kind, name)
    setting = getfield(_open_shock_refinements(_OPEN_SHOCK_SETTINGS[kind]), name)
    _open_shock_history(kind, setting; times = 1:1, seed = 1)
    start = time()
    megabytes(bytes) = round(bytes / 1e6; digits = 1)
    function watch(whole, st)
        r = st.last_report
        println((;
            time = whole,
            seconds = round(time() - start; digits = 1),
            r.level,
            stages = r.rhs_evaluations,
            model = megabytes(Base.summarysize(st)),
            live = megabytes(Base.gc_live_bytes()),
            peak = megabytes(Sys.maxrss()),
        ))
        flush(stdout)
    end
    Profile.init(; n = 10^8, delay = 0.01)
    Profile.@profile _open_shock_history(kind, setting; times = stop:stop, seed = 1, watch)
    context = IOContext(stdout, :displaysize => (1000, 200))
    samples = round(Int, (time() - start) / 0.01)
    Profile.print(context; C = true, format = :flat, sortedby = :count, mincount = samples ÷ 50)
    return nothing
end

stop = isempty(ARGS) ? 1 : parse(Int, ARGS[1])
if length(ARGS) == 3
    follow(stop, Symbol(ARGS[2]), Symbol(ARGS[3]))
elseif length(ARGS) <= 1
    main(stop)
else
    error("Usage: open_hall_shock.jl [END [KIND NAME]]")
end
