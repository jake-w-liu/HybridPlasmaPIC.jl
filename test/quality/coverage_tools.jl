using Test, Main.TestSupport
include("../../tools/coverage_report.jl")
include("../../tools/seeded_faults.jl")

@testset "Coverage traces, testset reports and fault prefixes agree" begin
    mktempdir() do directory
        trace = joinpath(directory, "fixture.info")
        prefix = "ext/pencil_"
        label = "ext/pencil_fixture.jl"
        @test _coverage_label(raw"ext\pencil_") == prefix
        @test occursin(HOST_EXTENSIONS, label)
        @test !occursin(HOST_EXTENSIONS, "ext/cuda_hybrid/kernels.jl")
        open(trace, "w") do io
            for file in (
                ("test", "probe.jl"),
                ("tools", "coverage_common.jl"),
                ("ext", "pencil_fixture.jl"),
            )
                println(io, "SF:", joinpath(ROOT, file...))
                println(io, "DA:7,0,checksum")
                println(io, "DA:9,2,checksum")
                println(io, "end_of_record")
            end
        end
        visits, count = read_traces(directory)
        @test count == 1
        @test visits[label] == Dict(7 => 0, 9 => 2)
        eligible = SeededFaults.executed_lines([trace])
        @test eligible[label] == Set([9])
        @test startswith(label, SeededFaults._coverage_label(prefix))
        output = joinpath(directory, "testsets.tsv")
        history = Dict{String,Dict{Int,Int}}()
        TestSupport._append_trace(output, "first", trace, history)
        TestSupport._append_trace(output, "same", trace, history)
        @test readlines(output) == ["T\tfirst", "S\t$label\t9", "T\tsame"]
    end
end
