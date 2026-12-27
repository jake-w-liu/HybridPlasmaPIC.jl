# Case 48 exact-mean hybrid histories with a half kick on the first interval
# and the joined kick thereafter. Keep the original limits, seeds and loading.
include("../../../validation/48_collision_split_order/run.jl")

const POLICY = :coulomb_joined_boris_coulomb
const SETTING = (; _SPLIT_SETTING..., hybrid_split = POLICY)

function campaign(name)
    run = _SPLIT_RUNS[name]
    # In the original 11-level hybrid sweep, these follow three one-sided
    # levels (481:528) and precede the three Takizuka–Abe levels (609:656).
    offset = name === :unequal ? 576 : 528
    (; cells, rate, times, seeds, per_cell) = SETTING
    (; k) = _SPLIT_FAMILIES.hybrid
    reference = _split_reference(:hybrid, k, 2π / k / cells, rate, times)
    println((; name, policy = POLICY, per_cell, version = VERSION, threads = Threads.nthreads()))
    histories = map(eachindex(run.steps)) do index
        h = run.steps[index]
        observations = map(1:seeds) do i
            seed = offset + seeds * (index - 1) + i
            trial = @timed _split_history(:hybrid, run, SETTING, h, seed)
            println((;
                name,
                h,
                seed,
                trial.time,
                trial.bytes,
                trial.gctime,
                peak = Sys.maxrss(),
                amplitudes = trial.value,
            ))
            flush(stdout)
            trial.value
        end
        stack(observations)
    end
    rows, table =
        _split_rows(:hybrid, name, run, histories, reference; model = :hybrid_joined_boris)
    foreach(println, table)
    foreach(println, rows)
    return all(row -> row[5] <= row[6], rows)
end

selection = isempty(ARGS) ? (:unequal, :two_sided) : Tuple(Symbol.(ARGS))
all(name -> name in (:two_sided, :unequal), selection) || error("expected two_sided or unequal")
all(map(campaign, selection)) || error("hybrid joined Boris check failed")
