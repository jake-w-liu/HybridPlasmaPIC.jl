using Test, HybridPlasmaPIC
include(joinpath(pwd(), "test/models/support/radiating_empic.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
@show VERSION pathof(H) Threads.nthreads()
const cap = Q(2)^-20
function status(options, v, dts; ko = :release, cooled = cap / 6)
    build() = beam(options; variable_dt = v, receiver = (; capacity = cap, cooling_power = cap))
    run = build()
    foreach(dt -> step!(run..., dt), dts)
    s = H._checkpoint_state(run...)
    h = s.receiver_history
    @show s.schema_version dts h.before.released / cap h.before.absorbed.energy / cap h.after.released /
                                                                                      cap h.after.absorbed.energy /
                                                                                          cap
    b = h.before
    if ko == :release
        b = merge(b, (; released = cooled, absorbed = merge(b.absorbed, (; energy = cap))))
    elseif ko == :dry
        b = merge(b, (; released = b.released - cap / 16,))
    elseif ko == :excess
        b = merge(b, (; absorbed = merge(b.absorbed, (; energy = b.absorbed.energy + cap / 16)),))
    end
    a = H._empic_receiver_advance(s.receiver, b, s.ledger.last, Q(dts[end]))
    bad = deepcopy(merge(s, (; receiver_history = (; before = b, after = a),)))
    target = build()
    try
        H._restore_checkpoint_state!(target..., bad)
        d = radiation_ledger(target[1]).receiver
        @show ko :accepted d.stored_energy / cap d.total.released / cap
    catch e
        @show ko e
    end
end
for opt in
    ((;), (; n_sub = 2), (; n_sub = 4, species_stride = [2, 0]), SCHEDULES.calendar, FULL_TIME)
    status(opt, true, (1 / 4, 1 / 8, 1 / 16))
end
status((; species_dt = [1.0, 0], event_budget = 16), false, (1 / 4, 1 / 4, 1 / 4); ko = :dry)
status((; species_dt = [1.0, 0], event_budget = 16), false, (1 / 4, 1 / 4, 1 / 4); ko = :excess)
status(
    (; species_dt = [3 / 8, 0], event_budget = 16),
    false,
    (1 / 4, 1 / 4, 1 / 4, 1 / 4);
    ko = :dry,
)
