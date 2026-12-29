module First
include("probe.jl")
end
module Second
include("more.jl")
end
module Third
include("single.jl")
function first_only()
    for period in (3 / 16, 1 / 4)
        build() =
            beam((; species_dt = [period, 0], event_budget = 16); variable_dt = true, receiver)
        run = build()
        foreach(dt -> step!(run..., dt), (1 / 4, 1 / 16, 1 / 32))
        state = H._checkpoint_state(run...)
        @show period state.inner.event_phase.report.initial.last state.receiver_history.before.released /
                                                                 cap state.receiver_history.before.absorbed.energy /
                                                                     cap
        try_history(build, state)
        delta = 33cap / 32 - state.receiver_history.before.absorbed.energy
        for endpt in (:before, :after)
            state = put(x -> x + delta, :receiver_history, endpt, :absorbed, :energy)(state)
        end
        @show state.receiver_history.before.released / cap state.receiver_history.before.absorbed.energy /
                                                           cap
        try_history(build, state)
    end
end
first_only()
end
