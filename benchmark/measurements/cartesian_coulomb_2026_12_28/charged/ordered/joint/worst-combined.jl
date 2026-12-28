module Worst
using LinearAlgebra
BLAS.set_num_threads(1)
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
function eval_mask(reuse, k, p, t, x)
    grid = _des_visit_grid((; a = 8, b = 8, cells = 512, self_a = true, self_b = true, reuse))
    other = _des_self_bounds((128,), 512)
    return _des_visit_history_fit(grid, other, x, p, t, k)
end
function run()
    for reuse in (true, false),
        (p, t, x) in (
            (64, 16, 56),
            (64, 16, 32),
            (64, 16, 1),
            (64, 16, 0),
            (48, 8, 56),
            (40, 8, 32),
            (64, 16, 14),
        )

        !reuse && x > 32 && continue
        answer = eval_mask(reuse, 4, p, t, x)
        bytes = @allocated eval_mask(reuse, 4, p, t, x)
        n = 100
        timer = @elapsed for _ = 1:n
            eval_mask(reuse, 4, p, t, x)
        end
        println((; reuse, p, t, x, answer, bytes, us = round(timer / n * 1e6, digits = 2)))
    end
end
run()
end
