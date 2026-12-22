# Print the time and compile time of each testset. With HPIC_TEST_TRACE set and line
# coverage on, also write the package lines that each testset ran. Nested testsets take
# the type of their parent, so one ReportedTestSet reports every testset below it.
#
# An MPI program runs as
#
#   mpiexec -n 2 julia test/support/testset_report.jl PROGRAM ARGUMENTS...
#
# where rank 0 prints the report and the first failed test ends the run.
using Test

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
    # Short nested testsets would only lengthen the log.
    REPORT_RANK == "0" && (depth <= 1 || seconds >= 1) && println("[testset] ", row)
    trace = get(ENV, "HPIC_TEST_TRACE", "")
    # Deeper testsets count towards the one that contains them.
    isempty(trace) || depth > 3 || _trace_lines("$trace-$REPORT_RANK.tsv", row)
    return Test.finish(ts.inner; print_results = REPORT_RANK == "0")
end

# Append the lines whose visit counts grew since the last traced testset ended.
function _trace_lines(path, row)
    snapshot = tempname() * ".info"
    ccall(:jl_write_coverage_data, Cvoid, (Cstring,), snapshot)
    open(path, "a") do io
        println(io, "T\t", row)
        source, visits, grown = "", Dict{Int,Int}(), Int[]
        for entry in eachline(snapshot)
            if startswith(entry, "SF:")
                source = relpath(entry[4:end], REPOSITORY)
                visits = get!(Dict{Int,Int}, REPORT_VISITS, source)
                empty!(grown)
            elseif startswith(entry, "DA:")
                line, count = parse.(Int, split(SubString(entry, 4), ','))
                count > get(visits, line, 0) && push!(grown, line)
                visits[line] = count
            elseif entry == "end_of_record" && !isempty(grown) && !startswith(source, "test/")
                println(io, "S\t", source, '\t', join(grown, ','))
            end
        end
    end
    rm(snapshot)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    let program = abspath(popfirst!(ARGS))
        @testset ReportedTestSet failfast = true "$(basename(program))" begin
            include(program)
        end
    end
end
