# Exercise the MPI exchanges of the CUDA checkpoint reader up to the first
# resident allocation. The old and new communicators can have different sizes.
using Test
import MPI

mktempdir() do base
    script = joinpath(@__DIR__, "support", "cuda_slab_restart.jl")
    julia = `$(Base.julia_cmd()) -O0 --threads=1 --project=$(Base.active_project())`
    command = `$(MPI.mpiexec()) -n 3 $julia $script $base`
    passed = success(run(ignorestatus(command)))
    @test passed
end
