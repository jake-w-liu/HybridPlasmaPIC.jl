# Cross the 4,096-marker population with both layouts. Compare four fine
# trajectories on the current solver to the saved, pre-change histories.
#   mpiexec -n 4 julia --startup-file=no -t1 layouts.jl
using PencilFFTs
include("../../pencil_hybrid_collision_order.jl")

function archived(per_slice, seed)
    ranks = per_slice == 4096 ? 2 : 4
    rows = readlines(joinpath(@__DIR__, "direct-$ranks-$per_slice.txt"))
    row = only(filter(contains("seed = $seed,"), rows))
    data = first(split(last(split(row, "ComplexF64[")), "]"))
    return parse.(ComplexF64, split(data, ", "))
end

function compare_layout(comm)
    ranks = MPI.Comm_size(comm)
    ranks == 1 && return
    grid = distributed_fourier_grid(CELLS, LENGTHS; comm, process_grid = (2, ranks ÷ 2))
    # First seed at the finest registered step in each family.
    for per_slice in (4096, 8192)
        ranks == 2 && per_slice == 8192 && continue
        for (name, seed) in zip(keys(_SPLIT_RUNS), (513, 561, 593, 641))
            run = _SPLIT_RUNS[name]
            history =
                wave_history(grid, per_slice, run, last(run.steps), seed, :coulomb_boris_coulomb)
            difference = maximum(abs, history .- archived(per_slice, seed))
            show_row(comm; ranks, per_slice, name, seed, difference, history)
            isfinite(difference) && difference <= 256eps() || error("wave comparison failed")
        end
    end
end

MPI.Init()
MPI.Comm_size(MPI.COMM_WORLD) == 4 || error("launch four MPI ranks")
for_rank_counts(compare_layout)
