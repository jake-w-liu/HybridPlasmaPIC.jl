using LinearAlgebra, HybridPlasmaPIC, Statistics
const H = HybridPlasmaPIC
const calls = parse(Int, ARGS[3])
@assert calls in (1, 4)
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
f = joinpath(pwd(), "benchmark/ionizing_electrostatic.jl")
Base.include_string(@__MODULE__, first(split(read(f, String), "cost(sample) =")), f)
include(joinpath(pwd(), "benchmark/source_restart.jl"))
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
function original(filename, target, replacement)
    file = joinpath(ARGS[1], "src", "io", filename)
    s = read(file, String)
    if target == :_ionizing_es_replay_products
        s = replace(s, "_ionizing_es_product_probability" => "_audit183_oldprobability")
    end
    code = Meta.parseall(s)
    for fn in code.args
        fn isa Expr && fn.head == :function || continue
        sig = fn.args[1]
        while sig isa Expr && sig.head in (:where, :(::))
            sig = sig.args[1]
        end
        sig isa Expr && sig.head == :call && sig.args[1] == target || continue
        sig.args[1] = replacement
        return Core.eval(H, fn)
    end
    error("Cannot find $target")
end
for fn in (:_ionizing_es_possible_removals, :_ionizing_es_possible_survivors)
    original("ionizing_electrostatic_checkpoint.jl", fn, fn)
end
const oldcheck = original(
    "ionizing_electrostatic_checkpoint.jl",
    :_validate_ionizing_es_removed_checkpoint,
    :_audit183_oldcheck,
)
const oldprob = original(
    "ionizing_es_product_reuse_checkpoint.jl",
    :_ionizing_es_product_probability,
    :_audit183_oldprobability,
)
const oldreplay = original(
    "ionizing_es_product_reuse_checkpoint.jl",
    :_ionizing_es_replay_products,
    :_audit183_oldreplay,
)
const old = (oldcheck, oldreplay)
const current = (H._validate_ionizing_es_removed_checkpoint, H._ionizing_es_replay_products)
function execute(impl, st, record)
    phase = record.source
    first(impl)(st, phase, phase.inner.species..., record)
    st.product_stock === nothing ? nothing : last(impl)(st, phase, record)
end
function measured(impl, n, st, record)
    t = @timed for i = 1:(n*calls)
        execute(impl, st, record)
    end
    return (ms = 1e3 * t.time, bytes = t.bytes, gc_ms = 1e3 * t.gctime)
end
function control_pairs(name, kind, trial, n, st, record)
    a, b = Float64[], Float64[]
    bytesA, bytesB = Int[], Int[]
    for k = 1:11
        before, after = if isodd(k)
            measured(old, 1, st, record), measured(trial, n, st, record)
        else
            result = measured(trial, n, st, record)
            measured(old, 1, st, record), result
        end
        println((; name, kind, k, before, after, peak = Sys.maxrss()))
        push!(a, before.ms)
        push!(b, after.ms)
        push!(bytesA, before.bytes)
        push!(bytesB, after.bytes)
    end
    rm, mp = median(b) / median(a), median(b ./ a)
    screen = n == 2 ? min(rm, mp) > 1.5 : max(rm, mp) <= 1.5
    println(
        "SUMMARY ",
        (;
            name,
            kind,
            rm,
            mp,
            first_ms = median(a),
            second_ms = median(b),
            bytesA = minimum(bytesA),
            bytesB = minimum(bytesB),
            screen,
        ),
    )
    flush(stdout)
end
function examine(name)
    st, _ = build(name)
    record = deserialize(joinpath(ARGS[2], string(name)))
    # Since the forced-assignment checks, a separate second result
    # carries constraints for the final birth matching pass. On these
    # ordinary files there should be no forced assignment. Compare the
    # entire old result and verify a round trip of the complete state.
    prior = execute(old, st, record)
    result = execute(current, st, record)
    if st.product_stock !== nothing
        @assert result isa Tuple && length(result) == 2
        @assert result[2] === nothing
        @assert same(prior, result[1])
    else
        @assert same(prior, result)
    end
    restored = build(name)
    H._restore_checkpoint_state!(restored..., deepcopy(record))
    @assert same(record, H._checkpoint_state(restored...))
    println((; name, matched = true))
    flush(stdout)
    measured(old, 1, st, record)
    measured(old, 2, st, record)
    measured(current, 1, st, record)
    control_pairs(name, :same, old, 1, st, record)
    control_pairs(name, :double, old, 2, st, record)
    control_pairs(name, :changed, current, 1, st, record)
end
@assert calls == 1
foreach(
    examine,
    (:equal_pairs, :unequal_pairs, :atoms, :mixed_atoms, :atoms_in_cells, :atoms_on_paths),
)
