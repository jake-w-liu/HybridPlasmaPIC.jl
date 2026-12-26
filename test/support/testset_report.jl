# Print the time and compile time of each testset. With HPIC_TEST_TRACE set and line
# coverage on, also write the package lines that each testset ran. Nested testsets take
# the type of their parent, so one ReportedTestSet reports every testset below it. Of the
# ranks of an MPI launch, rank 0 prints the report.
using Test
include("../../tools/coverage_common.jl")

struct ReportedTestSet <: Test.AbstractTestSet
    inner::Test.DefaultTestSet
    started::Float64
    compiled::Float64
end

function ReportedTestSet(description::AbstractString; options...)
    parent = Test.get_testset()
    failfast = parent isa ReportedTestSet && parent.inner.failfast
    inner = Test.DefaultTestSet(description; failfast, options...)
    return ReportedTestSet(inner, time(), _compile_seconds())
end

const REPOSITORY = normpath(joinpath(@__DIR__, "..", ".."))
const REPORT_RANK = get(ENV, "PMI_RANK", "0") # Set by the MPICH launcher.
const REPORT_VISITS = Dict{String,Dict{Int,Int}}()

Base.cumulative_compile_timing(true)
_compile_seconds() = first(Base.cumulative_compile_time_ns()) / 1e9

Test.record(ts::ReportedTestSet, result) = Test.record(ts.inner, result)

function Test.finish(ts::ReportedTestSet)
    depth = Test.get_testset_depth()
    seconds = round(time() - ts.started; digits = 1)
    compile = round(_compile_seconds() - ts.compiled; digits = 1)
    row = "depth=$depth seconds=$seconds compile=$compile name=$(ts.inner.description)"
    # Short nested testsets would only lengthen the log. One string per row keeps the rows of
    # several processes apart.
    REPORT_RANK == "0" && (depth <= 1 || seconds >= 1) && print(stderr, "[testset] $row\n")
    trace = get(ENV, "HPIC_TEST_TRACE", "")
    # Deeper testsets count towards the one that contains them.
    isempty(trace) || depth > 3 || _trace_lines("$trace-$REPORT_RANK.tsv", row)
    return Test.finish(ts.inner; print_results = REPORT_RANK == "0")
end

# Append the lines whose visit counts grew since the last traced testset ended.
function _trace_lines(path, row)
    return _with_coverage_snapshot(snapshot -> _append_trace(path, row, snapshot))
end

function _append_trace(path, row, snapshot, history = REPORT_VISITS)
    open(path, "a") do io
        println(io, "T\t", row)
        source, visits, grown = "", Dict{Int,Int}(), Int[]
        for entry in eachline(snapshot)
            if startswith(entry, "SF:")
                source = _coverage_source(entry[4:end], REPOSITORY)
                visits = get!(Dict{Int,Int}, history, source)
                empty!(grown)
            elseif startswith(entry, "DA:")
                line, count = _coverage_visit(entry)
                count > get(visits, line, 0) && push!(grown, line)
                visits[line] = count
            elseif entry == "end_of_record" && !isempty(grown)
                startswith(source, "test/") && continue
                source == "tools/coverage_common.jl" && continue
                println(io, "S\t", source, '\t', join(grown, ','))
            end
        end
    end
    return nothing
end
