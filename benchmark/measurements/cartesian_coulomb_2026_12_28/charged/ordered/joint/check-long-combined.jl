module Long
using LinearAlgebra, Test
BLAS.set_num_threads(1)
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))

function check_repeated()
    masks = Set(UInt64(m) for grid in _DES_VISITS for m in grid if m > 0)
    count = 0
    full = 0
    for mask = one(UInt64):UInt64(32767)
        vals = [v for v = 0:14 if isodd(mask >> v)]
        exhaustive = mask in masks
        history = falses(14 * 20 + 1)
        history[1] = true
        for k = 1:20
            for i = (k*14+1):-1:1
                history[i] = any(v -> i > v && history[i-v], vals)
            end
            targets = 0:14k
            for x in targets
                expected = history[x+1]
                actual = _des_repeated_visits_fit(mask, x, k)
                actual == expected || error((mask, vals, k, x, expected, actual))
                count += 1
                full += exhaustive
            end
        end
    end
    println((; masks = length(masks), all_masks = 32767, full, checked = count))
end
function unbounded()
    large = Int(typemax(UInt32)) - 1
    for k in (5, 11, large), reuse in (false, true)
        cfg = (; a = 3, b = 2, cells = 2, self_a = true, self_b = true, reuse)
        grid = _des_visit_grid(cfg)
        other = _des_self_bounds((), 2)
        n = reuse ? 3 : 2
        @test _des_visit_history_fit(grid, other, n * k, 4k, k, k)
        @test !_des_visit_history_fit(grid, other, n * k - 1, 4k, k, k)
        @test _des_visit_history_fit(grid, other, 0, 4k, k, k)
        @test !_des_visit_history_fit(grid, other, 1, 4k, k, k)
        @test _des_visit_history_fit(grid, other, n * div(k, 2), 4k, k, k)
        @test 0 == @allocated _des_visit_history_fit(grid, other, n * k, 4k, k, k)
    end
end
@time check_repeated()
@testset "Long saturated histories" unbounded()
end
