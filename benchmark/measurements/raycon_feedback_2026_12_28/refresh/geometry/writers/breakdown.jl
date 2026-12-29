using HybridPlasmaPIC, LinearAlgebra, Test
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
@show VERSION pkgdir(H) BLAS.get_num_threads() Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
flush(stdout)

function oh(f, label)
    s = @timed f()
    println(label, " ", (s.time, s.bytes, s.gctime, s.compile_time, Sys.maxrss()))
    flush(stdout)
    s.value
end
function pieces(mesh, heat, moments)
    ray, k = heat.ray, heat.ray_species
    base = H._tah_rf_ray_problem(ray.problem)
    samples = H._tah_ion_rf_si_samples(heat, moments)
    electron = H._tah_rf_profile_correction(
        ray,
        base,
        ray.electron_species,
        [(n, te) for (n, _, te) in samples],
    )
    ion = H._tah_rf_profile_correction(ray, base, k, [(n, ti) for (n, ti, _) in samples])
    problem = H.Raycon._with_flux_profiles(base, electron, ion)
    trace = oh("trace") do
        H._tah_rf_run_trace(ray, problem)
    end
    transport = only(oh("paths") do
        H._tah_ray_absorption_paths(trace, length(problem.acharge))
    end)
    sigma, y, dep = transport.sigma, transport.y, transport.dep
    segs = [j for j = 2:length(sigma) if dep[k, j] != dep[k, j-1]]
    @show length(sigma) length(segs)
    Q = H._exact_rational
    oh("cuts") do
        [
            H._tah_ray_cuts(
                mesh,
                Q(y[1, j-1]),
                Q(y[2, j-1]),
                Q(y[1, j]) - Q(y[1, j-1]),
                Q(y[2, j]) - Q(y[2, j-1]),
            ) for j in segs
        ]
    end
    oh("slopes") do
        [H._tah_ray_slopes(sigma, dep, k, j, Q(dep[k, j]) - Q(dep[k, j-1])) for j in segs]
    end
    oh("map") do
        H._tah_raycon_ion_power(
            mesh,
            problem,
            trace,
            k,
            heat.launch_power,
            heat.calibration,
            H._tah_rf_deposition(heat),
        )
    end
end

function main(cells)
    st = oh("built") do
        live(setup(), cells, 4; warm = true, deposition = :resolved)
    end
    oh("advance") do
        advance!(st, 4)
    end
    for i = 1:4
        println((; i, cells))
        GC.gc(true)
        raw = joinpath(@__DIR__, "old-$cells.raw")
        archive = joinpath(@__DIR__, "old-$cells.arc")
        oh("save") do
            save_checkpoint(raw, st)
        end
        oh("archive") do
            archive_run(archive, st)
        end
        saved = oh("snap") do
            H._tah_checkpoint_snapshot_locked(st, st.owners)
        end
        pop = oh("layout") do
            H._tah_checkpoint_layout(saved, st)
        end
        oh("whole") do
            H._tah_validate_checkpoint_locked(saved, st)
        end
        heat = st.ion_rf_heating
        history = saved.ion_rf_phase
        phase = H._tah_ion_rf_receiver(history)
        ex = H._tah_rf_interval_exposure(
            heat,
            saved.time,
            saved.last_dt,
            phase.elapsed,
            phase.opening,
        )
        node_power = oh("trace-map") do
            H._tah_ion_rf_replay_power(st.mesh, heat, history)
        end
        oh("kick") do
            H._tah_ion_rf_replay_receiver(st.mesh, pop[heat.population], phase, ex, node_power)
        end
        oh("ion") do
            H._tah_ion_rf_replay(st, history, saved.time, saved.step, saved.last_dt, pop)
        end
        @assert pieces(st.mesh, heat, history.moments) == (node_power, history.power)
        @assert agrees(deserialize(raw), saved)
        @assert agrees(load_archive(archive).state, saved)
        @assert iszero(toroidal_annulus_diagnostics(st).accounting_defect)
    end
end
for v in ARGS
    main(parse(Int, v))
end
