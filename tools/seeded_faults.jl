# Seed small faults in the source and report which ones the selected tests notice.
#
# test/runtests.jl includes this file after the tests when HPIC_SEEDED_FAULTS holds
# "SEED COUNT SOURCE...", where each SOURCE is the start of a path such as src/models/hall.
# Line tracing of the package must be on, because only lines that the tests ran are changed.
# A fault that survives shows a result that no test checks, or a change without any effect.
module SeededFaults

using HybridPlasmaPIC, Random, Test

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
    ex isa Expr &&
    ((ex.head === :function && length(ex.args) == 2) ||
     (ex.head === :(=) && is_signature(first(ex.args))) ||
     (ex.head === :macrocall && ex.args[1] in FOLLOWED_MACROS && is_definition(last(ex.args))))

function describe(fault)
    shown(ex) = replace(first(string(ex), 70), r"\s+" => " ")
    place = "$(fault.source):$(fault.line)"
    # A changed branch is described by its condition.
    fault.original isa Expr && fault.original.head in (:if, :elseif) &&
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
    source = relpath(path, ROOT)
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

# Line visits that the runtime has counted so far, for the package sources only.
function executed_lines()
    snapshot = tempname() * ".info"
    ccall(:jl_write_coverage_data, Cvoid, (Cstring,), snapshot)
    executed, source = Dict{String,Set{Int}}(), ""
    for row in eachline(snapshot)
        if startswith(row, "SF:")
            source = relpath(row[4:end], ROOT)
        elseif startswith(row, "DA:") && !endswith(row, ",0")
            line = parse(Int, first(split(row[4:end], ',')))
            push!(get!(Set{Int}, executed, source), line)
        end
    end
    rm(snapshot)
    return executed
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

function main(run_file, files, request)
    seed, count = parse.(Int, request[1:2])
    sources = request[3:end]
    found = Fault[]
    root = joinpath(ROOT, "src", "HybridPlasmaPIC.jl")
    collect_faults!(found, root, HybridPlasmaPIC, executed_lines())
    filter!(fault -> any(source -> startswith(fault.source, source), sources), found)
    shuffle!(Xoshiro(seed), found)
    unique!(fault -> (fault.source, fault.line), found) # At most one fault on each line.
    chosen = first(found, count)
    println("[fault] $(length(found)) executed lines can hold a fault")
    # A fault can still crash Julia. This file holds the number of the last fault, so that the
    # program can be started again and continue with the next one.
    record = get(ENV, "HPIC_LAST_SEEDED_FAULT", tempname())
    number, state = isfile(record) ? split(read(record, String)) : ("0", "finished")
    last_fault = parse(Int, number)
    state == "started" && println("[fault] noticed by a crash: $(describe(chosen[last_fault]))")
    run_tests(run_file, files) # A failure without a fault ends the run here.
    for i = (last_fault+1):length(chosen)
        fault = chosen[i]
        started = time()
        write(record, "$i started")
        # A fault can make a loop endless, and then nothing can continue in this process.
        watch = Timer(600; spawn = true) do _
            println("[fault] noticed without an end after 600 s: $(describe(fault))")
            flush(stdout)
            write(record, "$i finished")
            exit(1)
        end
        Core.eval(fault.target, changed_definition(fault))
        verdict = noticed(run_file, files) ? "noticed" : "SURVIVED"
        Core.eval(fault.target, fault.definition)
        close(watch)
        seconds = round(time() - started; digits = 1)
        println("[fault] $verdict in $seconds s: $(describe(fault))")
        flush(stdout)
        write(record, "$i finished")
    end
    return nothing
end

end
