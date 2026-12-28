using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
const rays = setup()
function measure_once(f, label)
    sample = @timed f()
    println(label, " ", sample.time, " ", sample.bytes)
    flush(stdout)
    sample.value
end
function probe(st, saved)
    pop = measure_once("layout") do
        H._tah_checkpoint_layout(saved, st)
    end
    measure_once("live") do
        H._tah_live_phase(st, st.owners)
    end
    measure_once("snap") do
        H._tah_checkpoint_snapshot_locked(st, st.owners)
    end
    measure_once("whole") do
        H._tah_validate_checkpoint_locked(saved, st)
    end
    if st.ion_rf_heating !== nothing
        history = saved.ion_rf_phase
        heat = st.ion_rf_heating
        phase = H._tah_ion_rf_receiver(history)
        ex = H._tah_rf_interval_exposure(
            heat,
            saved.time,
            saved.last_dt,
            phase.elapsed,
            phase.opening,
        )
        node_power = measure_once("trace") do
            H._tah_ion_rf_replay_power(st.mesh, heat, history)
        end
        measure_once("replay") do
            H._tah_ion_rf_replay_receiver(st.mesh, pop[heat.population], phase, ex, node_power)
        end
        measure_once("ion") do
            H._tah_ion_rf_replay(st, history, saved.time, saved.step, saved.last_dt, pop)
        end
    end
end
for ions in (true, false), cells in (8, 16)
    st = live(rays, cells, 4; warm = ions, deposition = :resolved)
    path = joinpath(ARGS[1], string(cells, "-", ions, ".raw"))
    load_checkpoint!(st, path)
    saved = deserialize(path)
    for trial = 1:2
        println((; ions, cells, trial))
        probe(st, saved)
    end
end
