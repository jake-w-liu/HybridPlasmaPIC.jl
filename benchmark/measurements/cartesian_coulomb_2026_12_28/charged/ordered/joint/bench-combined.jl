module Bench
using LinearAlgebra, Test
BLAS.set_num_threads(1)
module Old
include("before.jl")
end
module New
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
function check(::Val{new}, counts, active, cells, reuse, k, p, t, x) where {new}
    M = new ? New : Old
    rows = map(n -> (; weight = Base.OneTo(n)), counts)
    phase = (;
        pair_events = p,
        triplets = t,
        total_pair_events = (k + 1) * p,
        total_triplets = (k + 1) * t,
        cross = (; pair_events = x, total_pair_events = (k + 1) * x),
    )
    cross = (; species = (1, 2), pairing = reuse ? :reuse : :matched)
    return M._des_coulomb_inventory(i -> active[i], "audit", phase, k + 1, rows, cells, cross)
end
function loopcase(version, cfg, n)
    for _ = 1:n
        check(version, cfg...)
    end
end
function timing(cfg, n = 10_000)
    totals = map((false, true)) do new
        version = Val(new)
        loopcase(version, cfg, 8)
        alloc = @allocated loopcase(version, cfg, 1)
        runs = [@elapsed(loopcase(version, cfg, n)) for _ = 1:5]
        (; ns = round(Int, sort!(runs)[3] * 1e9 / n), host_bytes = alloc)
    end
    println((; cfg, old = totals[1], new = totals[2]))
end
function measure()
    println((;
        VERSION,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        table_bytes = Base.summarysize(New._DES_VISITS),
    ))
    table_time = @timed [New._des_visit_table(r, b) for r in (false, true), b in (false, true)]
    println((; build_ms = round(table_time.time * 1e3, digits = 3), build_bytes = table_time.bytes))
    for reuse in (false, true)
        for k in (1, 2, 4, 8)
            timing(((3, 2), (true, true), 2, reuse, k, 4, 1, reuse ? 3 : 2))
        end
        timing(((8, 8), (true, true), 8, reuse, 4, 8, 2, 8))
        timing(((8, 8), (true, true), 8, reuse, 4, 10, 2, 8))
        timing(((8, 8, 8), (true, true, true), 8, reuse, 4, 15, 3, 8), 1000)
        timing(((8, 8, 8), (true, false, true), 8, reuse, 4, 10, 2, 8), 1000)
        timing(((8, 8), (true, true), 8, reuse, 4, 0, 0, 8))
        timing(((4096, 4096), (true, true), 256, reuse, 4, 4096, 0, 4096))
        timing(((2^31 - 3, 2^31 - 3), (true, true), 2^31 - 3, reuse, 2^32 - 2, 0, 0, 2^31 - 3))
    end
end
measure()
end
