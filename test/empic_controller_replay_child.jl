# Fresh-process replay child for test_empic_controller_replay.jl. The target
# stepper is constructed here, so its FFT plans, buffers and object addresses
# are all new relative to the parent process.
using HybridPlasmaPIC, Serialization
include("empic_controller_replay_fixture.jl")
const F = EMPICControllerReplayFixture
const H = HybridPlasmaPIC

function main(raw::AbstractString, output::AbstractString)
    es, ps = F.fixture(Float64, EMPIC; D = 1, weighted = true)
    load_checkpoint!(es, ps, raw)
    step_empic!(es, ps, 1 / 1024)
    serialize(output, H._checkpoint_state(es, ps))
    return nothing
end

main(ARGS[1], ARGS[2])
