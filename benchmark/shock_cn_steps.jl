# Whole-step time and allocation of the 3-D shock with implicit fields on two revisions.
# Each observation is a fresh single-threaded process, and the revisions alternate. Both
# checkouts need the same instantiated Project.toml and Manifest.toml, which
# shared_environment.jl copies to the baseline.
#
#   julia --threads=1 --project=. benchmark/shock_cn_steps.jl BASELINE
#
# The baseline of the recorded results is ce52836b, the first solver with implicit fields.
# Times are observations without a gate. Both revisions must reach the same state.
using Serialization

const CURRENT = realpath(joinpath(@__DIR__, ".."))
const CASES = ((32, 8, 8), (48, 15, 9), (64, 16, 16))
const ROUNDS = 5
const STEPS = 5

# The parent stays free of the package. Only children load it.
if !isempty(ARGS) && ARGS[1] == "--child"
    using HybridPlasmaPIC
end

function child(n, path)
    nx, ny, nz = n
    load = HybridPlasmaPIC._load_shock3d
    # Transverse field noise gives the implicit solve work in every direction.
    sh, ps = load(; MA = 3, nx, ny, nz, Lx = nx / 2, Ly = ny / 2, Lz = nz / 2, db_turb = 0.1)
    setup() = ShockCNWorkspace(sh, ps)
    setup()
    prepared = @timed setup()
    workspace = prepared.value
    advance() = step_shock3d!(sh, ps, 0.02; NB = 2, field_method = :cn, cn_workspace = workspace)
    advance()
    steps = [@timed(advance()) for _ = 1:STEPS]
    serialize(path, (sh.B, ps.x, ps.v))
    record = (
        minimum(step -> step.time, steps),
        minimum(step -> step.bytes, steps),
        prepared.time,
        prepared.bytes,
    )
    println("STEP ", join(record, ' '))
    return nothing
end

function observe(root, n)
    return mktempdir() do directory
        path = joinpath(directory, "state.bin")
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
        output = read(`$command $(@__FILE__) --child $(join(n, ',')) $path`, String)
        fields = split(only(filter(startswith("STEP "), split(output, '\n'))))
        step, bytes, setup, setup_bytes = parse.(Float64, fields[2:5])
        return (; step, bytes, setup, setup_bytes, state = deserialize(path))
    end
end

middle(values) = sort(values)[(end+1)÷2]

# Largest difference of two states, relative to the largest entry of each array.
function difference(a, b)
    pairs = Iterators.flatten(zip(first, second) for (first, second) in zip(a, b))
    return maximum(pairs) do (x, y)
        size(x) == size(y) || error("The revisions kept different particles")
        isempty(x) ? 0.0 : maximum(abs, x .- y) / max(1.0, maximum(abs, x))
    end
end

function compare(n, baseline)
    before, after = NamedTuple[], NamedTuple[]
    for round = 1:ROUNDS
        order = ((baseline, before), (CURRENT, after))
        for (root, rows) in (isodd(round) ? order : reverse(order))
            push!(rows, observe(root, n))
        end
    end
    for (revision, rows) in (("baseline", before), ("current", after))
        step_ms = 1e3 * middle([row.step for row in rows])
        step_range_ms = 1e3 .* extrema(row.step for row in rows)
        step_mb = middle([row.bytes for row in rows]) / 1e6
        setup_ms = 1e3 * middle([row.setup for row in rows])
        setup_mb = middle([row.setup_bytes for row in rows]) / 1e6
        println((; cells = n, revision, step_ms, step_range_ms, step_mb, setup_ms, setup_mb))
    end
    speedup = middle([row.step for row in before]) / middle([row.step for row in after])
    state_difference = difference(first(before).state, first(after).state)
    println((; cells = n, speedup, state_difference))
    flush(stdout)
    # Each linear solve stops at a relative residual of 100 eps. Six steps of two
    # solves leave a wide margin below this bound.
    state_difference <= 1e-9 || error("The revisions reach different states")
    return nothing
end

if !isempty(ARGS) && ARGS[1] == "--child"
    length(ARGS) == 3 || error("Usage: shock_cn_steps.jl --child NX,NY,NZ STATE")
    child(Tuple(parse.(Int, split(ARGS[2], ','))), ARGS[3])
else
    length(ARGS) == 1 || error("Usage: shock_cn_steps.jl BASELINE")
    foreach(n -> compare(n, realpath(ARGS[1])), CASES)
end
