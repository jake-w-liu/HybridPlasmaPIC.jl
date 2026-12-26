# Merge the LCOV traces of all test jobs and list the source that no test ran.
#
#   julia --startup-file=no tools/coverage_report.jl TRACES OUTPUT
#
# OUTPUT receives functions.tsv, with every definition that has no executed line, and
# lines.tsv, with the unexecuted line ranges of the other definitions. Julia counts no
# visit to a call that it evaluates during compilation, so a short trait function can be
# listed although tests depend on it. The device extensions need hardware and are left out.
include("coverage_common.jl")
const ROOT = realpath(joinpath(@__DIR__, ".."))
const HOST_EXTENSIONS = r"^ext/(pencil_|HybridPlasmaPIC(IO|PencilFFTS)Ext)"

# Sum the visits of each line over all traces, by path relative to the repository.
function read_traces(directory)
    traces = [
        joinpath(base, file) for (base, _, files) in walkdir(directory) for
        file in files if endswith(file, ".info")
    ]
    isempty(traces) && error("No coverage trace in $directory")
    visits = Dict{String,Dict{Int,Int}}()
    for trace in traces
        lines = Dict{Int,Int}()
        for row in eachline(trace)
            if startswith(row, "SF:")
                lines = get!(Dict{Int,Int}, visits, _coverage_source(row[4:end], ROOT))
            elseif startswith(row, "DA:")
                line, count = _coverage_visit(row)
                lines[line] = get(lines, line, 0) + count
            end
        end
    end
    return visits, length(traces)
end

is_signature(ex) =
    ex isa Expr &&
    (ex.head === :call || (ex.head in (:where, :(::)) && is_signature(first(ex.args))))
is_definition(ex) =
    (ex.head === :function && length(ex.args) == 2) ||
    (ex.head === :(=) && is_signature(first(ex.args)))

last_line(ex, line) = line
last_line(node::LineNumberNode, line) = max(line, node.line)
last_line(ex::Expr, line) = foldl((latest, arg) -> last_line(arg, latest), ex.args; init = line)

# Collect the outermost definitions below an expression that starts at `line`.
function definitions!(found, ex::Expr, line)
    if is_definition(ex)
        signature = replace(string(first(ex.args)), r"\s+" => " ")
        stop = last_line(ex, line)
        push!(found, (; first = line, last = stop, signature = first(signature, 120)))
    elseif !(ex.head in (:quote, :inert, :macro))
        for arg in ex.args
            if arg isa LineNumberNode
                line = arg.line
            elseif arg isa Expr
                definitions!(found, arg, line)
            end
        end
    end
    return found
end

# Join lines into ranges. Lines between two entries that hold no code are included.
function ranges(lines, known)
    joined = UnitRange{Int}[]
    for line in lines
        if !isempty(joined) && !any(in(known), (last(joined[end])+1):(line-1))
            joined[end] = first(joined[end]):line
        else
            push!(joined, line:line)
        end
    end
    return joined
end

function report(traces, output)
    visits, count = read_traces(traces)
    mkpath(output)
    missed = NamedTuple[]
    partial = NamedTuple[]
    total = executed = 0
    for root in ("src", "ext"), (base, _, files) in walkdir(joinpath(ROOT, root)), file in files
        path = _coverage_source(joinpath(base, file), ROOT)
        endswith(file, ".jl") && (root == "src" || occursin(HOST_EXTENSIONS, path)) || continue
        lines = get(visits, path, Dict{Int,Int}())
        tree = Meta.parseall(read(joinpath(ROOT, path), String); filename = path)
        for definition in definitions!(NamedTuple[], tree, 1)
            total += 1
            known = filter(line -> haskey(lines, line), definition.first:definition.last)
            if !any(line -> lines[line] > 0, known)
                push!(missed, (; path, definition...))
                continue
            end
            executed += 1
            for range in ranges(filter(line -> lines[line] == 0, known), known)
                push!(partial, (; path, range, definition.signature))
            end
        end
    end
    sort!(missed; by = row -> row.first - row.last)
    sort!(partial; by = row -> -length(row.range))
    open(joinpath(output, "functions.tsv"), "w") do io
        println(io, "lines\tlocation\tsignature")
        for row in missed
            location = string(row.path, ':', row.first)
            println(io, row.last - row.first + 1, '\t', location, '\t', row.signature)
        end
    end
    open(joinpath(output, "lines.tsv"), "w") do io
        println(io, "lines\tlocation\tsignature")
        for row in partial
            location = string(row.path, ':', first(row.range), '-', last(row.range))
            println(io, length(row.range), '\t', location, '\t', row.signature)
        end
    end
    println((; traces = count, definitions = total, executed, unexecuted = length(missed)))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: coverage_report.jl TRACES OUTPUT")
    report(ARGS[1], ARGS[2])
end
