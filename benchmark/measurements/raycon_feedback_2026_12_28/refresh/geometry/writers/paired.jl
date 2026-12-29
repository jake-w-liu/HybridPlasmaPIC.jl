using HybridPlasmaPIC, LinearAlgebra, Test
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
@show VERSION pkgdir(H) BLAS.get_num_threads() Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
flush(stdout)

function cycles()
    c = Ref{UInt64}(0)
    h = ccall((:GetCurrentThread, "kernel32"), stdcall, Ptr{Cvoid}, ())
    ok = ccall((:QueryThreadCycleTime, "kernel32"), stdcall, Int32, (Ptr{Cvoid}, Ref{UInt64}), h, c)
    ok != 0 || error("Thread cycle counter unavailable")
    c[]
end
function measured(f, profile, trial, label)
    before = cycles()
    s = @timed f()
    elapsed = cycles() - before
    println(
        join(
            (
                "cost",
                first(ARGS),
                profile,
                trial,
                label,
                s.time,
                s.bytes,
                s.gctime,
                s.compile_time,
                elapsed,
                Sys.maxrss(),
            ),
            ',',
        ),
    )
    flush(stdout)
    return s.value
end
function receiver(profile, cells)
    rays = setup()
    if profile == "small"
        return live(rays, cells, 2; warm = true)
    end
    st = live(rays, cells, 4; warm = true, deposition = :resolved)
    if profile == "both"
        _, heat = source(rays, st.mesh.n, Float64; deposition = :resolved)
        p = deepcopy(st.owners)
        st = ToroidalAnnulusHybridPIC(
            st.mesh,
            p;
            pe0 = copy(st.fields.pe),
            rf_heating = heat,
            ion_rf_heating = st.ion_rf_heating,
        )
        init!(st, p)
    end
    return st
end
function power(st)
    d = toroidal_annulus_diagnostics(st)
    @test iszero(d.accounting_defect)
    @test d.step * DT == d.time
    budget(d, true)
    if st.rf_heating !== nothing
        budget(d, false)
    end
end
function run_profile(profile, cells, steps, n)
    println("initializing ", profile)
    st = receiver(profile, cells)
    @test nparticles(only(st.owners)) == (profile == "small" ? 4 : 8) * cells * (2cells + 1) * 3
    advance!(st, steps)
    power(st)
    label = first(ARGS)
    path(s, t) = joinpath(@__DIR__, "$s-$profile.$t")
    raw = path(label, "raw")
    arc = path(label, "arc")
    save_checkpoint(raw, st)
    archive_run(arc, st)
    opening = deserialize(raw)
    @test agrees(load_archive(arc).state, opening)
    if profile in ("ion8", "ion16")
        @test agrees(opening, deserialize(joinpath(@__DIR__, "old-$cells.raw")))
    end
    if label != "A1"
        @test agrees(opening, deserialize(path("A1", "raw")))
        @test agrees(opening, load_archive(path("A1", "arc")).state)
    end
    for trial = 1:n
        GC.gc(true)
        for op in (isodd(trial) ? (:save, :archive) : (:archive, :save))
            if op == :save
                measured(profile, trial, :save) do
                    save_checkpoint(raw, st)
                end
            else
                measured(profile, trial, :archive) do
                    archive_run(arc, st)
                end
            end
        end
        @test agrees(deserialize(raw), opening)
        @test agrees(load_archive(arc).state, opening)
    end
    println(join(("size", label, profile, filesize(raw), filesize(arc)), ','))
    H._tah_ion_rf_replay_power(st.mesh, st.ion_rf_heating, st.ion_rf_phase)
    for trial = 1:3
        measured(profile, trial, :trace) do
            H._tah_ion_rf_replay_power(st.mesh, st.ion_rf_heating, st.ion_rf_phase)
        end
    end
    advance!(st, 2)
    power(st)
    save_checkpoint(path(label, "end"), st)
    if label != "A1"
        @test agrees(deserialize(path(label, "end")), deserialize(path("A1", "end")))
    end
    flush(stdout)
end
@testset "A195 paired writers" begin
    cycles()
    run_profile("ion8", 8, 4, 6)
    run_profile("small", 2, 4, 6)
    run_profile("both", 8, 4, 6)
    run_profile("ion16", 16, 4, 4)
end
