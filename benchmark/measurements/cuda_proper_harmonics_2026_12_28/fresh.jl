# A writer and reader each run in a new Julia process, outside MPI.
using Serialization
include("analytic.jl")
include("device.jl")

function check_restart(R, dim, dir, mode)
    raw, arc, expected = (joinpath(dir, file) for file in ("raw", "archive", "oracle"))
    if mode == "write"
        mkdir(dir)
        state, _ = setup(R, dim, true, 8)
        for _ = 1:3
            step!(state)
        end
        saved = snap(state)
        @test saved.step == 3 && saved.time == R(3 / 128)
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 101)
        @test isequal(snap(state), saved)
        step!(state)
        advanced = snap(state)
        @test advanced.step == 4 && advanced.time == R(4 / 128)
        serialize(expected, (saved, advanced))
    else
        saved, advanced = deserialize(expected)
        for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            target, _ = setup(R, dim, true, 8; ppc = 2)
            @test target.step == 0 && !isequal(snap(target), saved)
            @test load(target, path) === target
            @test isequal(snap(target), saved)
            @test step!(target) === target
            CUDA.synchronize()
            @test isequal(snap(target), advanced)
        end
    end
end

function run_check(mode, dir)
    @assert mode in ("write", "read")
    mode == "write" && mkdir(dir)
    @testset "Fresh CUDA proper stream $mode" begin
        for R in (Float32, Float64), D = 1:3
            @testset "$R D$D" begin
                check_restart(R, Val(D), joinpath(dir, "$(R)-$D"), mode)
            end
            println((; mode, R, D))
            flush(stdout)
        end
    end
end
run_check(ARGS...)
