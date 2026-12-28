# The entire fresh.jl snapshot, including provenance, must match within
# a release. Across releases only these two package versions should change.
using Serialization
include("analytic.jl")
include("device.jl")

function cross(R, dim, dir, from, to)
    raw, arc, expected = (joinpath(dir, file) for file in ("raw", "archive", "oracle"))
    saved, advanced = deserialize(expected)
    @test saved.runtime == advanced.runtime
    @test saved.runtime.cuda == saved.runtime.cufft == from
    @test saved.time == R(3 / 128) && saved.step == 3
    @test advanced.time == R(4 / 128) && advanced.step == 4
    expected_runtime = merge(saved.runtime, (; cuda = to, cufft = to))
    for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
        target, _ = setup(R, dim, true, 8; ppc = 2)
        @test target.step == 0 && snap(target).runtime == expected_runtime
        @test load(target, path) === target
        @test isequal(snap(target), merge(saved, (; runtime = expected_runtime)))
        @test step!(target) === target
        CUDA.synchronize()
        @test isequal(snap(target), merge(advanced, (; runtime = expected_runtime)))
    end
end

function run_cross(dir, from, to)
    @assert (from, to) in (("6.4.1", "6.6.0"), ("6.6.0", "6.4.1"))
    @assert string(pkgversion(CUDA)) == string(pkgversion(CUDA.cuFFT)) == to
    @testset "Fresh CUDA proper stream $from to $to" begin
        for R in (Float32, Float64), D = 1:3
            @testset "$R D$D" begin
                cross(R, Val(D), joinpath(dir, "$(R)-$D"), from, to)
            end
            println((; from, to, R, D))
            flush(stdout)
        end
    end
end
run_cross(ARGS...)
