# Case 48 hybrid controls. Assign disjoint seed ranges to workers as needed,
# then read the complete, ordered seed blocks to estimate the two slopes.
include("../../../validation/48_collision_split_order/run.jl")
using Serialization

const CONTROLS = (one_sided = 480, takizuka_abe = 608)
const SETTING = (; _SPLIT_SETTING..., hybrid_split = :coulomb_joined_boris_coulomb)

function worker(directory, lo, hi)
    mkpath(directory)
    println((; lo, hi, version = VERSION, threads = Threads.nthreads()))
    for seed = lo:hi
        name = seed <= 528 ? :one_sided : :takizuka_abe
        run = _SPLIT_RUNS[name]
        index = cld(seed - CONTROLS[name], SETTING.seeds)
        h = run.steps[index]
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
        serialize(joinpath(directory, "$seed.bin"), trial.value)
    end
end

function report(directory, name)
    (; cells, rate, times, seeds) = SETTING
    (; k) = _SPLIT_FAMILIES.hybrid
    run = _SPLIT_RUNS[name]
    reference = _split_reference(:hybrid, k, 2π / k / cells, rate, times)
    histories = map(eachindex(run.steps)) do index
        offset = CONTROLS[name] + seeds * (index - 1)
        stack([deserialize(joinpath(directory, "$seed.bin")) for seed = offset+1:offset+seeds])
    end
    rows, table =
        _split_rows(:hybrid, name, run, histories, reference; model = :hybrid_joined_boris)
    foreach(println, table)
    foreach(println, rows)
    return all(row -> row[5] <= row[6], rows)
end

if length(ARGS) == 3
    worker(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
elseif length(ARGS) == 1
    all(map(name -> report(ARGS[1], name), keys(CONTROLS))) || error("control check failed")
else
    error("provide a directory and optionally a first and last seed")
end
