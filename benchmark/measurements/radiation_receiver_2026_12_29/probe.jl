using Test, HybridPlasmaPIC, Serialization
include(joinpath(pwd(), "test/models/support/radiating_empic.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
@show VERSION pathof(H) Threads.nthreads()
cap = Q(2)^-20
function trial(; v = true)
    beam(
        (; species_dt = [1.0, 0], event_budget = 16);
        variable_dt = v,
        receiver = (; capacity = cap, cooling_power = cap),
    )
end
for v in (true, false)
    run = trial(; v)
    for dt in (v ? (1 / 4, 1 / 8, 1 / 16) : (1 / 4, 1 / 4, 1 / 4))
        step!(run..., dt)
        r = radiation_ledger(run[1])
        @show v run[1].source_clock Float64(r.last.energy) r.receiver.stored_energy / cap r.receiver.last.released /
                                                                                          cap
    end
    s = H._checkpoint_state(run...)
    ph = s.inner.event_phase
    @show keys(ph) keys(ph.report)
    @show ph.report.kicks
    for change in (:momentum, :cooling)
        bad = deepcopy(s)
        for endpoint in (:before, :after)
            bad =
                change === :momentum ?
                put(p -> (p[1] + 1, p[2], p[3]), :receiver_history, endpoint, :absorbed, :momentum)(
                    bad,
                ) : put(q -> q + cap / 24, :receiver_history, endpoint, :released)(bad)
        end
        dest = trial(; v)
        try
            H._restore_checkpoint_state!(dest..., bad)
            r = radiation_ledger(dest[1])
            @show change :accepted r.receiver.stored_energy / cap r.receiver.total.released / cap Float64(
                r.receiver.total.absorbed.momentum[1],
            )
            h = v ? 1 / 2 : 1 / 4
            step!(dest..., h)
            @show change radiation_ledger(dest[1]).receiver.stored_energy / cap
        catch e
            @show change e
        end
    end
end
