module EMPICControllerReplayProcessTests
using HybridPlasmaPIC, Test, Serialization
include("empic_controller_replay_fixture.jl")
const F = EMPICControllerReplayFixture
const H = HybridPlasmaPIC

@testset "Fresh-process controller replay" begin
    T = Float64
    es, ps = F.fixture(T, EMPIC; D = 1, weighted = true)
    mktempdir() do directory
        raw = joinpath(directory, "controller.chk")
        output = joinpath(directory, "child.bin")
        step_empic!(es, ps, T(1 / 1024))
        save_checkpoint(raw, es, ps)
        step_empic!(es, ps, T(1 / 1024))
        expected = H._checkpoint_state(es, ps)
        child = joinpath(@__DIR__, "empic_controller_replay_child.jl")
        project = dirname(@__DIR__)
        command = `$(Base.julia_cmd()) --startup-file=no --project=$project $child $raw $output`
        run(command)
        @test isfile(output)
        actual = deserialize(output)
        @test isequal(actual, expected)
    end
end
end
