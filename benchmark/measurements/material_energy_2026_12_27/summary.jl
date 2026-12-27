# Reduce the four completed logs. Trial zero warms the operation in that process.
using Statistics
const directory = isempty(ARGS) ? (@__DIR__) : only(ARGS)
const native =
    ("build", "step", "diagnostics", "snapshot", "save", "load", "archive", "read_archive")
const cases = ("grazing", "returning_relativistic", "collecting_box_relativistic")
function reduce_logs(directory)
    groups = Dict{Tuple{String,String,String},Dict{Tuple{Int,Int},NTuple{4,Float64}}}()
    for pair = 1:2, (policy, prefix) in (("v3", "parent"), ("v4", "revised"))
        lines = readlines(joinpath(directory, "$(prefix)_$pair.txt"))
        @assert "all service checks passed" in lines
        for line in lines
            startswith(line, "trial,v") || continue
            _, version, run, name, index, operation, seconds, bytes, gc, size = split(line, ',')
            @assert version == policy && parse(Int, run) == pair && name in cases
            trial = parse(Int, index)
            @assert 0 <= trial <= 4
            iszero(trial) && continue
            key = (policy, name, operation)
            results = get!(() -> Dict{Tuple{Int,Int},NTuple{4,Float64}}(), groups, key)
            @assert !haskey(results, (pair, trial))
            results[(pair, trial)] = parse.(Float64, (seconds, bytes, gc, size))
        end
    end
    println(
        "policy,case,operation,samples,median_ms,min_ms,max_ms,median_bytes,median_gc_ms,median_file_bytes",
    )
    for name in cases, op in (native..., "migrate", "migrate_archive"), policy in ("v3", "v4")
        policy == "v3" && !(op in native) && continue
        results = pop!(groups, (policy, name, op))
        @assert length(results) == 8
        rows = collect(values(results))
        time = 1000 .* first.(rows)
        millis(x) = round(x; digits = 6)
        println(
            join(
                (
                    policy,
                    name,
                    op,
                    length(time),
                    millis(median(time)),
                    millis(minimum(time)),
                    millis(maximum(time)),
                    median(getindex.(rows, 2)),
                    millis(1000 * median(getindex.(rows, 3))),
                    median(last.(rows)),
                ),
                ',',
            ),
        )
    end
    @assert isempty(groups)
end
reduce_logs(directory)
