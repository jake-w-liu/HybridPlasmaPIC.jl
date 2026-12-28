using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))

const rays = setup()
receiver(cells, ions) = live(rays, cells, 4; warm = ions, deposition = :resolved)
prefix(dir, cells, ions) = joinpath(dir, string(cells, "-", ions))

function cost(cells, ions, trial, operation, sample)
    println(
        join(
            (
                "sample",
                cells,
                ions,
                trial,
                operation,
                sample.time,
                sample.bytes,
                sample.gctime,
                Sys.maxrss(),
            ),
            ',',
        ),
    )
    flush(stdout)
    return sample.value
end

function write_trial(dir, cells, ions, trial)
    base = prefix(dir, cells, ions)
    measure_one(op, sample) = cost(cells, ions, trial, op, sample)
    st = measure_one(:build, @timed receiver(cells, ions))
    @test nparticles(only(st.owners)) == cells * (2cells + 1) * 3 * 4 * (ions ? 2 : 1)
    measure_one(:advance, @timed advance!(st, 4))
    d = measure_one(:diagnostic, @timed toroidal_annulus_diagnostics(st))
    @test d.step == 4 && d.time == 4DT
    @test iszero(d.accounting_defect)
    ledger = budget(d, ions)
    measure_one(:save, @timed save_checkpoint(base * ".raw", st))
    measure_one(:archive, @timed archive_run(base * ".arc", st))
    println((;
        cells,
        ions,
        trial,
        ledger,
        raw = filesize(base * ".raw"),
        archive = filesize(base * ".arc"),
    ))
    expected = H._checkpoint_state(st)
    for (op, read!, ext) in ((:read, load_checkpoint!, ".raw"), (:unarchive, load_archive!, ".arc"))
        fresh = receiver(cells, ions)
        measure_one(op, @timed read!(fresh, base * ext))
        @test agrees(H._checkpoint_state(fresh), expected)
    end
    advance!(st, 2)
    @test iszero(toroidal_annulus_diagnostics(st).accounting_defect)
    if trial < 2
        save_checkpoint(base * ".end", st)
    else
        @test agrees(H._checkpoint_state(st), deserialize(base * ".end"))
    end
    flush(stdout)
end

function verify(dir, parent, cells, ions)
    base, original = prefix(dir, cells, ions), prefix(parent, cells, ions)
    opening = deserialize(base * ".raw")
    expected = deserialize(base * ".end")
    @test agrees(opening, deserialize(original * ".raw"))
    @test agrees(expected, deserialize(original * ".end"))
    for file in unique((base, original)),
        (read!, ext) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))

        st = receiver(cells, ions)
        @test read!(st, file * ext) === st
        @test agrees(H._checkpoint_state(st), opening)
        advance!(st, 2)
        @test agrees(H._checkpoint_state(st), expected)
        d = toroidal_annulus_diagnostics(st)
        @test d.step == 6 && d.time == 6DT && iszero(d.accounting_defect)
        budget(d, ions)
    end
end

@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@testset "Resolved live receiver costs and continuation" begin
    if first(ARGS) == "write"
        dir = only(ARGS[2:end])
        mkdir(dir)
        for ions in (false, true)
            write_trial(dir, 2, ions, 0)
            for trial = 1:3, cells in (isodd(trial) ? (8, 16) : (16, 8))
                GC.gc(true)
                write_trial(dir, cells, ions, trial)
            end
        end
    else
        @assert first(ARGS) == "read" && length(ARGS) == 3
        for ions in (false, true), cells in (8, 16)
            verify(ARGS[2], ARGS[3], cells, ions)
        end
    end
end
