# Seed small faults in the source and report which ones the selected tests notice.
#
# test/runtests.jl includes this file after the tests when HPIC_SEEDED_FAULTS holds
# "SEED COUNT SOURCE...", where each SOURCE is the start of a path such as src/models/hall.
# With HPIC_SEEDED_FAULT_SHARE = "K N" this process tries the K-th of N shares of the faults.
# Line tracing of the package must be on, because only lines that the tests ran are changed.
# A fault that survives shows a result that no test checks, or a change without any effect.
module SeededFaults

using HybridPlasmaPIC, Random, Serialization, Test
include("coverage_common.jl")

const ROOT = normpath(joinpath(@__DIR__, ".."))
const SWAPS = Dict(
    :+ => :-,
    :- => :+,
    :* => :/,
    :/ => :*,
    :.+ => :.-,
    :.- => :.+,
    :.* => :./,
    :./ => :.*,
    :< => :<=,
    :<= => :<,
    :> => :>=,
    :>= => :>,
    :(==) => :(!=),
    :(!=) => :(==),
    :min => :max,
    :max => :min,
    :sin => :cos,
    :cos => :sin,
    :floor => :ceil,
    :ceil => :floor,
)
# Types, messages and metadata do not take part in the calculation.
const SKIPPED_HEADS = (:(::), :curly, :where, :quote, :inert, :string, :meta, :import, :using)
const SKIPPED_CALLS = (:throw, :error, :ArgumentError, :DimensionMismatch, :println, :print)
const FOLLOWED_MACROS = Symbol.(("@inbounds", "@inline", "@noinline", "@views", "@simd", "@."))

struct Fault
    source::String
    line::Int
    place::Vector{Int} # Indices that lead from the definition to the changed expression.
    original::Any
    change::Any        # The new expression, or nothing for a deleted statement.
    target::Module
    definition::Expr
end

is_signature(ex) =
    ex isa Expr &&
    (ex.head === :call || (ex.head in (:where, :(::)) && is_signature(first(ex.args))))
is_definition(ex) =
    ex isa Expr && (
        (ex.head === :function && length(ex.args) == 2) ||
        (ex.head === :(=) && is_signature(first(ex.args))) ||
        (ex.head === :macrocall && ex.args[1] in FOLLOWED_MACROS && is_definition(last(ex.args)))
    )

function describe(fault)
    shown(ex) = replace(first(string(ex), 70), r"\s+" => " ")
    place = "$(fault.source):$(fault.line)"
    # A changed branch is described by its condition.
    fault.original isa Expr &&
        fault.original.head in (:if, :elseif) &&
        return "$place negate $(shown(first(fault.original.args)))"
    fault.change === nothing && return "$place delete $(shown(fault.original))"
    return "$place $(shown(fault.original)) => $(shown(fault.change))"
end

is_guard(ex) = ex isa Expr && ex.head in (:&&, :||)
is_call(ex) = ex isa Expr && ex.head === :call && !(first(ex.args) in SKIPPED_CALLS)

# Changes of one expression that keep it valid.
function changes(ex)
    ex isa Bool && return [!ex]
    ex isa Integer && return [ex + one(ex)]
    ex isa AbstractFloat && return [iszero(ex) ? one(ex) : 2ex]
    ex isa Expr && !isempty(ex.args) || return [] # An empty tuple has no arguments.
    name = first(ex.args)
    if ex.head === :call && length(ex.args) == 3 && haskey(SWAPS, name)
        return [Expr(:call, SWAPS[name], ex.args[2], ex.args[3])]
    elseif ex.head === :call && name in (:+, :*) && length(ex.args) > 3
        return [Expr(:call, ex.args[1:(end-1)]...)]
    elseif ex.head === :call && name === :- && length(ex.args) == 2
        return [ex.args[2]]
    elseif ex.head === :comparison
        i = findfirst(k -> iseven(k) && haskey(SWAPS, ex.args[k]), eachindex(ex.args))
        i === nothing && return []
        changed = copy(ex)
        changed.args[i] = SWAPS[ex.args[i]]
        return [changed]
    elseif ex.head in (:if, :elseif)
        return [Expr(ex.head, Expr(:call, :!, name), ex.args[2:end]...)]
    elseif ex.head === :(+=) && !(ex.args[2] isa Integer)
        return [Expr(:(-=), ex.args...)]
    elseif ex.head === :(-=) && !(ex.args[2] isa Integer)
        return [Expr(:(+=), ex.args...)]
    end
    return []
end

# Call `emit` for each possible fault below an expression.
function each_fault(emit, ex, place, line)
    ex.head in SKIPPED_HEADS && return nothing
    ex.head === :call && first(ex.args) in SKIPPED_CALLS && return nothing
    ex.head === :macrocall && !(first(ex.args) in FOLLOWED_MACROS) && return nothing
    for (i, argument) in enumerate(ex.args)
        if argument isa LineNumberNode
            line = argument.line
            continue
        end
        # Skip the name of a call or keyword, the header of a method and the condition of an
        # open loop, which could then run forever.
        i == 1 && ex.head in (:call, :kw, :function, :while, :macrocall, :->, :.) && continue
        i == 1 && ex.head === :(=) && is_signature(argument) && continue
        # A `try` without `catch` holds `false` in place of the missing parts.
        ex.head === :try && argument isa Bool && continue
        at = [place; i]
        for change in changes(argument)
            emit(line, at, argument, change)
        end
        if ex.head === :block && i < length(ex.args) && (is_guard(argument) || is_call(argument))
            emit(line, at, argument, nothing)
        end
        argument isa Expr && each_fault(emit, argument, at, line)
    end
    return nothing
end

# Follow the include tree, because it decides the module of each definition.
function collect_faults!(found, path, target, executed)
    tree = Meta.parseall(read(path, String); filename = path)
    source = _coverage_source(path, ROOT)
    lines = get(executed, source, Set{Int}())
    function visit(ex, target, line)
        ex isa Expr || return nothing
        if ex.head === :macrocall && first(ex.args) == GlobalRef(Core, Symbol("@doc"))
            visit(last(ex.args), target, line)
        elseif ex.head === :module
            name = ex.args[findfirst(argument -> argument isa Symbol, ex.args)]
            visit(last(ex.args), getfield(target, name), line)
        elseif ex.head === :call && first(ex.args) === :include
            collect_faults!(found, normpath(dirname(path), ex.args[2]), target, executed)
        elseif is_definition(ex)
            each_fault(ex, Int[], line) do at_line, place, original, change
                at_line in lines || return nothing
                push!(found, Fault(source, at_line, place, original, change, target, ex))
            end
        elseif ex.head in (:block, :toplevel)
            for argument in ex.args
                argument isa LineNumberNode ? (line = argument.line) : visit(argument, target, line)
            end
        end
        return nothing
    end
    visit(tree, target, 1)
    return found
end

# Without its bounds checks a method with a wrong index would damage the memory of Julia.
with_bounds_checks(ex) = ex
function with_bounds_checks(ex::Expr)
    ex.head === :macrocall &&
        first(ex.args) === Symbol("@inbounds") &&
        return with_bounds_checks(last(ex.args))
    return Expr(ex.head, map(with_bounds_checks, ex.args)...)
end

function changed_definition(fault)
    definition = deepcopy(fault.definition)
    parent = foldl((ex, i) -> ex.args[i], fault.place[1:(end-1)]; init = definition)
    parent.args[fault.place[end]] = fault.change
    return with_bounds_checks(definition)
end

# The lines that count at least one visit in one of the coverage files.
function executed_lines(traces)
    executed, source = Dict{String,Set{Int}}(), ""
    for trace in traces, row in eachline(trace)
        if startswith(row, "SF:")
            source = _coverage_source(row[4:end], ROOT)
        elseif startswith(row, "DA:")
            line, count = _coverage_visit(row)
            iszero(count) && continue
            push!(get!(Set{Int}, executed, source), line)
        end
    end
    return executed
end

# Choose the faults of this process in the lines that the tests executed.
function choose_faults(request, traces)
    seed, count = parse.(Int, request[1:2])
    sources, executed, found = _coverage_label.(request[3:end]), executed_lines(traces), Fault[]
    collect_faults!(found, joinpath(ROOT, "src", "HybridPlasmaPIC.jl"), HybridPlasmaPIC, executed)
    for file in filter(endswith("Ext.jl"), readdir(joinpath(ROOT, "ext")))
        extension = Base.get_extension(HybridPlasmaPIC, Symbol(first(splitext(file))))
        extension === nothing ||
            collect_faults!(found, joinpath(ROOT, "ext", file), extension, executed)
    end
    filter!(fault -> any(source -> startswith(fault.source, source), sources), found)
    shuffle!(Xoshiro(seed), found)
    unique!(fault -> (fault.source, fault.line), found) # At most one fault on each line.
    println("[fault] $(length(found)) executed lines can hold a fault")
    share, shares = parse.(Int, split(get(ENV, "HPIC_SEEDED_FAULT_SHARE", "1 1")))
    return first(found, count)[share:shares:end]
end

function report(verdict, started, fault)
    println("[fault] $verdict in $(round(time() - started; digits = 1)) s: $(describe(fault))")
    flush(stdout)
end

# Run the files until the first failure.
function run_tests(run_file, files)
    @testset Test.DefaultTestSet failfast = true "Seeded fault" begin
        foreach(file -> Base.invokelatest(run_file, file), files)
    end
end

function noticed(run_file, files)
    try
        run_tests(run_file, files)
    catch
        return true
    end
    return false
end

# End this process after some seconds, or never for 0. A fault can make a loop endless, and then
# only the operating system can still act.
set_alarm(seconds) = ccall(:alarm, Cuint, (Cuint,), seconds)

# Try the faults one after another in this process.
function main(run_file, files, request)
    chosen = _with_coverage_snapshot(snapshot -> choose_faults(request, [snapshot]))
    if Sys.iswindows()
        # Windows lacks POSIX alarm. Keep a timeout outside the process
        # executing the changed definition, including a possible endless loop.
        tests = joinpath(ROOT, "test", "runtests.jl")
        julia = Base.julia_cmd()
        launch = `$julia --project=$(Base.active_project()) --code-coverage=none $tests $files`
        return run_isolated(launch, chosen)
    end
    # A fault can still end Julia. This file holds the number of the last fault, so that the
    # program can be started again and continue with the next one.
    record = get(ENV, "HPIC_LAST_SEEDED_FAULT", tempname())
    number, state = isfile(record) ? split(read(record, String)) : ("0", "finished")
    last_fault = parse(Int, number)
    state == "started" && println(
        "[fault] noticed by a crash, its memory or an endless loop: ",
        describe(chosen[last_fault]),
    )
    started = time()
    run_tests(run_file, files) # A failure without a fault ends the run here.
    limit = ceil(Int, 60 + 2 * (time() - started))
    for i = (last_fault+1):length(chosen)
        fault = chosen[i]
        started = time()
        write(record, "$i started")
        set_alarm(limit)
        Core.eval(fault.target, changed_definition(fault))
        verdict = noticed(run_file, files) ? "noticed" : "SURVIVED"
        Core.eval(fault.target, fault.definition)
        set_alarm(0)
        report(verdict, started, fault)
        write(record, "$i finished")
    end
    println("[fault] peak memory $(round(Sys.maxrss() / 2^30; digits = 1)) GiB")
    return nothing
end

# Try the faults of an MPI program. A rank that fails cannot tell the others, which would wait
# for it forever. So every fault gets a launch of its own, which ends at the first failed test.
function main_on_ranks(launch, request)
    # The ranks have written the lines that they ran, each into a file of its own.
    pattern = unsafe_string(Base.JLOptions().output_code_coverage)
    traces = filter(endswith(".info"), readdir(dirname(pattern); join = true))
    return run_isolated(launch, choose_faults(request, traces))
end

function run_isolated(launch, chosen)
    isempty(chosen) && return nothing
    return mktempdir() do directory
        path = joinpath(directory, "definition")
        command = addenv(
            launch,
            "HPIC_SEEDED_DEFINITION" => path,
            "HPIC_SEEDED_FAULTS" => nothing,
            "HPIC_TEST_TRACE" => nothing,
            "HPIC_TEST_QUEUE" => nothing,
            "HPIC_TEST_SHARE" => "1/1",
            "HPIC_TEST_PROCESSES" => "1",
        )
        try_definitions(command, path, chosen)
    end
end

function try_definitions(launch, path, chosen)
    # Run the tests with another definition. Return whether they ended in time and passed.
    function try_definition(target, definition, seconds)
        Core.eval(target, definition) # An invalid definition ends the run here.
        serialize(path, (target, definition))
        output = pipeline(ignorestatus(launch); stdout = devnull, stderr = devnull)
        process = run(output; wait = false)
        ended = try
            timedwait(() -> process_exited(process), seconds; pollint = 0.5) === :ok
        finally
            process_running(process) && kill(process)
            wait(process)
        end
        return ended, ended && success(process)
    end
    started = time()
    last(try_definition(chosen[1].target, chosen[1].definition, 3600)) ||
        error("The tests fail without a fault")
    limit = 60 + 2 * (time() - started)
    for fault in chosen
        started = time()
        ended, passed = try
            try_definition(fault.target, changed_definition(fault), limit)
        finally
            Core.eval(fault.target, fault.definition)
        end
        report(passed ? "SURVIVED" : ended ? "noticed" : "noticed without an end", started, fault)
    end
    return nothing
end

end
