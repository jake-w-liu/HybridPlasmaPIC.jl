using Test, HybridPlasmaPIC
include(joinpath(pwd(), "test/models/support/radiating_empic.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
@show VERSION pathof(H) Threads.nthreads()
const cap = Q(2)^-20
const receiver = (; capacity = cap, cooling_power = cap)
function try_history(build, state)
    run = build()
    try
        H._restore_checkpoint_state!(run..., state)
        r = radiation_ledger(first(run)).receiver
        @show :accepted r.stored_energy / cap Float64(r.total.absorbed.momentum[1])
    catch e
        @show e
    end
end
function momentum()
    build() = beam((; species_dt = [3 / 16, 0], event_budget = 16); variable_dt = true, receiver)
    run = build()
    foreach(dt -> step!(run..., dt), (1 / 4, 1 / 16, 1 / 32))
    state = H._checkpoint_state(run...)
    @show state.schema_version state.inner.event_phase.report.initial.last state.receiver_history.before.released /
                                                                           cap state.receiver_history.before.absorbed.energy /
                                                                               cap
    try_history(build, state)
    for endpt in (:before, :after)
        state = put(x -> x + 1, :receiver_history, endpt, :absorbed, :momentum, 1)(state)
    end
    try_history(build, state)
end
function dry(variable_dt)
    build() = beam((;); variable_dt, receiver)
    run = build()
    foreach(j -> step!(run..., 1 / 4), 1:4)
    state = H._checkpoint_state(run...)
    @show state.schema_version
    try_history(build, state)
    prior = H._empic_radiation_difference(state.ledger.total, state.ledger.last)
    absorbed = (; energy = cap, momentum = map(p -> p * cap / prior.energy, prior.momentum))
    for releases in (Q(1 // 4), Q(3 // 8), Q(1 // 2), Q(1 // 3))
        @show releases
        before = (; absorbed, released = cap * releases)
        after = H._empic_receiver_advance(state.receiver, before, state.ledger.last, Q(1 // 4))
        try_history(build, merge(state, (; receiver_history = (; before, after))))
    end
end
momentum()
dry(false)
dry(true)
