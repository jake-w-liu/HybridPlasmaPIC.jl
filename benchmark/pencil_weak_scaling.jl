# Run without mpiexec in the project containing HybridPlasmaPIC, MPI, PencilArrays and PencilFFTs.
# Each rank count gets fresh processes on the same runner. The parent owns no simulation.
#   julia --project=ENVIRONMENT benchmark/pencil_weak_scaling.jl electrostatic
import MPI

length(ARGS) == 1 && only(ARGS) in ("electrostatic", "electromagnetic", "hybrid") ||
    error("Usage: pencil_weak_scaling.jl electrostatic|electromagnetic|hybrid")
println((; julia = VERSION, cpu = Sys.CPU_NAME, threads = Sys.CPU_THREADS))
flush(stdout)
script = joinpath(@__DIR__, "pencil_family_steps.jl")
julia = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$(Base.active_project())`
for ranks in (2, 4, 8)
    run(`$(MPI.mpiexec()) -n $ranks $julia $script weak $ARGS`)
end
