# Run the same script on the previous and new sources in separate processes.
# CPU only. Arguments: cpu 1 0 save|check fresh-or-existing-directory
using Test, HybridPlasmaPIC, Serialization
const DIRECTORY = pop!(ARGS)
const MODE = pop!(ARGS)
@assert MODE in ("save", "check") && ARGS[1:2] == ["cpu", "1"]
MODE == "save" && mkdir(DIRECTORY)
include("sheet.jl")
const S = ImplicitSheetCost3D

function experiment(order, rep, refs, goal)
    GC.gc()
    st, setup = S.measured(() -> S.setup(order))
    solves = map(1:S.MACROS) do i
        _, cost = S.measured(() -> S.advance(st))
        ref = refs[i]
        if rep == 0
            S.check(st, S.diagnose(st), i, ref.solution, ref.prior, goal)
        end
        file = joinpath(DIRECTORY, "history-$order-$i")
        if MODE == "save" && rep == 0
            serialize(file, S.history(st))
        else
            @test isequal(S.history(st), deserialize(file))
        end
        return cost
    end
    d, diagnostics = S.measured(() -> S.diagnose(st))
    result = S.check(st, d, S.MACROS, refs[end].solution, refs[end].prior, goal)
    raw, arc = map(f -> joinpath(DIRECTORY, "$MODE-$order-$f"), ("raw", "archive"))
    _, write_raw = S.measured(() -> S.write_state(st, raw))
    _, write_archive = S.measured(() -> archive_run(arc, st, st.owners; rng_seed = 17))
    a, b = S.setup(order), S.setup(order)
    _, read_raw = S.measured(() -> S.read_state(a, raw))
    _, read_archive = S.measured(() -> load_archive!(b, b.owners, arc))
    @test isequal(S.history(a), S.history(st)) && isequal(S.history(b), S.history(st))
    foreach(S.advance, (st, a, b))
    @test isequal(S.history(a), S.history(st)) && isequal(S.history(b), S.history(st))
    extra = joinpath(DIRECTORY, "next-$order")
    if MODE == "save" && rep == 0
        serialize(extra, S.history(st))
    else
        @test isequal(deserialize(extra), S.history(st))
    end
    solve = (;
        wall = sum(c.wall for c in solves),
        sum_host_bytes = sum(c.sum_host_bytes for c in solves),
    )
    phase = (; setup, solve, diagnostics, write_raw, read_raw, write_archive, read_archive)
    for (name, cost) in pairs(phase)
        println((; MODE, order, rep, name, cost.wall, cost.sum_host_bytes))
    end
    println((; order, rep, result, peak = Int(Sys.maxrss())))
    flush(stdout)
end

@testset "Exact midpoint sheet histories and restarts" begin
    println((; VERSION, S.REPO, S.CELLS, S.P, S.RAILS, S.DT, S.ATOL, S.MACROS, MODE))
    for order in (S.ORDER == 0 ? (1, 2, 3) : (S.ORDER,))
        refs, goal = S.references(order)
        for rep = 0:3
            experiment(order, rep, refs, goal)
        end
    end
end
