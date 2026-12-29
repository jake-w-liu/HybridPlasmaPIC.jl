using HybridPlasmaPIC, LinearAlgebra, FFTW, Statistics, Serialization, Test
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
const parent = popfirst!(ARGS)
push!(ARGS, "post")
const source = joinpath(@__DIR__, "quiet.jl")
Base.include_string(@__MODULE__, first(split(read(source, String), "cost(t) =")), source)

# Use exactly the earlier save methods with renamed dispatch. Keep the
# independent inner ES validator, schema and serializer in common.
function previous()
    targets = (
        :_ionizing_es_cold_motion,
        :_ionizing_es_check_cold_mixing,
        :_ionizing_es_validate_cell_reservoir,
        :_ionizing_es_replay_cell_maxwell_transport,
        :_ionizing_es_replay_cell_maxwell_bath,
        :_ionizing_es_replay_cell_stock,
        :_ionizing_es_checkpoint_snapshot,
        :_validate_ionizing_es_checkpoint,
        :_validate_ionizing_es_source_checkpoint,
        :_validate_checkpoint_state,
        :_checked_checkpoint_state,
        :_save_checkpoint,
        :save_checkpoint,
    )
    names = Dict(name => Symbol("_prior_248", name) for name in targets)
    function rename_calls!(x, inner)
        if x isa Expr
            map!(y -> rename_calls!(y, inner), x.args, x.args)
            return x
        end
        inner && x === :_validate_checkpoint_state && return x
        return get(names, x, x)
    end
    files = (
        "integrators/ionizing_es_cell_reservoir.jl",
        "io/ionizing_es_cell_maxwellian_checkpoint.jl",
        "io/ionizing_electrostatic_checkpoint.jl",
        "io/checkpoint.jl",
    )
    methods = Symbol[]
    for file in files
        tree = Meta.parseall(read(joinpath(parent, "src", file), String))
        for expr in tree.args
            expr isa Expr && expr.head == :function || continue
            sig = expr.args[1]
            while sig isa Expr && sig.head in (:where, :(::))
                sig = sig.args[1]
            end
            sig isa Expr && sig.head == :call || continue
            fn = sig.args[1]
            fn in targets || continue
            if file == "io/checkpoint.jl"
                fn in (:_checked_checkpoint_state, :_save_checkpoint) || continue
            end
            push!(methods, fn)
            Core.eval(H, rename_calls!(expr, fn === :_validate_ionizing_es_checkpoint))
        end
    end
    @assert length(methods) == length(targets) && Set(methods) == Set(targets)
    println((; methods))
    return names[:save_checkpoint]
end
# Resolve the binding after the top-level expression installing it has finished.
const previous_name = previous()
const prior_save = getfield(H, previous_name)

function observe(fn, prepare, n)
    prepare(n)
    result = @timed for i = 1:n
        fn(i)
    end
    (; ms = 1e3 * result.time, bytes = result.bytes, gc_ms = 1e3 * result.gctime)
end

function adjacent(name, kind, old, trial, prepare)
    n = kind == :double ? 2 : 1
    aa, bb = Float64[], Float64[]
    alloc_a, alloc_b = Int[], Int[]
    for k = 1:11
        before, after = if isodd(k)
            observe(old, prepare, 1), observe(trial, prepare, n)
        else
            second = observe(trial, prepare, n)
            observe(old, prepare, 1), second
        end
        println((; name, kind, k, before, after, peak = Sys.maxrss()))
        push!(aa, before.ms)
        push!(bb, after.ms)
        push!(alloc_a, before.bytes)
        push!(alloc_b, after.bytes)
    end
    rm, mp = median(bb) / median(aa), median(bb ./ aa)
    screen = n == 2 ? min(rm, mp) > 1.5 : max(rm, mp) <= 1.5
    println(
        "SUMMARY ",
        (;
            name,
            kind,
            rm,
            mp,
            first_ms = median(aa),
            second_ms = median(bb),
            bytesA = minimum(alloc_a),
            bytesB = minimum(alloc_b),
            screen,
        ),
    )
    flush(stdout)
end

function paired_save(folder, name)
    moments = name != :stock_3
    file = joinpath(workspace, "prior", string(name))
    fixture = deserialize(file)
    st, s = setup(moments)
    load_checkpoint!(st, s, file)
    tmp = joinpath(folder, "checkpoint")
    earlier(_) = prior_save(tmp, st, s)
    updated(_) = save_checkpoint(tmp, st, s)
    prepare(_) = nothing
    for (fn, n) in ((earlier, 1), (earlier, 2), (updated, 1))
        observe(fn, prepare, n)
        @test same(fixture, deserialize(tmp))
    end
    println((; name, matched = true))
    for (kind, fn) in ((:same, earlier), (:double, earlier), (:changed, updated))
        adjacent(name, kind, earlier, fn, prepare)
        @test same(fixture, deserialize(tmp))
        @test same(fixture, H._checkpoint_state(st, s))
    end
end

function step_control()
    sim = setup(true)
    load_checkpoint!(sim..., joinpath(workspace, "prior", "bath_24"))
    for _ = 25:39
        step!(sim..., STEP)
    end
    # The internal record borrows particle and field arrays until serialization.
    record = deepcopy(H._checkpoint_state(sim...))
    @test record.step == 39
    step!(sim..., STEP)
    after = deepcopy(H._checkpoint_state(sim...))
    runs = (setup(true), setup(true))
    function prepare(n)
        for j = 1:n
            H._restore_checkpoint_state!(runs[j]..., deepcopy(record))
            @assert same(record, H._checkpoint_state(runs[j]...))
        end
    end
    advance(j) = step!(runs[j]..., STEP)
    for n in (1, 2)
        observe(advance, prepare, n)
        @test all(j -> same(after, H._checkpoint_state(runs[j]...)), 1:n)
    end
    println((name = :bath_40, matched = true))
    for kind in (:same, :double)
        adjacent(:bath_40, kind, advance, advance, prepare)
        @test all(run -> same(after, H._checkpoint_state(run...)), runs)
    end
end
@testset "Paired cold model observations" begin
    mktempdir() do folder
        for name in (:stock_3, :bath_3, :bath_24, :bath_48)
            paired_save(folder, name)
        end
    end
    step_control()
end
