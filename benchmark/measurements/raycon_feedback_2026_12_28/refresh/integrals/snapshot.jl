# Run write on the control, then read on the candidate in a fresh process.
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
const problem = setup()

function snapshots(action, dir, cells, ions)
    st = live(problem, cells, 4; warm = ions, deposition = :resolved)
    advance!(st, 4)
    reference = toroidal_annulus_diagnostics(st)
    @test iszero(reference.accounting_defect)
    budget(reference, ions)
    file = joinpath(dir, string(cells, "-", ions, ".bin"))
    if action == "write"
        serialize(file, reference)
    else
        @assert action == "read"
        @test agrees(reference, deserialize(file))
    end
    @show cells ions st.mesh.elongation nparticles(only(st.owners))
    for trial = 1:5
        GC.gc()
        timed = @timed toroidal_annulus_diagnostics(st)
        println(
            join(("diagnostic", cells, ions, trial, timed.time, timed.bytes, timed.gctime), ','),
        )
        @test agrees(reference, timed.value)
        flush(stdout)
    end
end

@testset "Exact comparison with a saved diagnostic" begin
    action, dir = ARGS
    action == "write" && mkdir(dir)
    for ions in (false, true), cells in (8, 16)
        snapshots(action, dir, cells, ions)
    end
end
