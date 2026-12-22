import MPI

length(ARGS) == 1 || error("Usage: ci_mpi_smoke.jl {core|pressure}")
section = only(ARGS)
ranks = parse(Int, ENV["MPI_RANKS"])
ranks in (2, 4, 8) || error("Unsupported MPI rank matrix size: $ranks")

test_directory = joinpath(@__DIR__, "..", "test")
program, arguments = if section == "core"
    joinpath(test_directory, "test_mpi_multirank.jl"), ["--core-only"]
elseif section == "pressure"
    joinpath(test_directory, "test_evolving_pressure_mpi.jl"), String[]
else
    error("Unsupported MPI smoke section: $section")
end

launcher = MPI.mpiexec()
launcher === nothing && error("MPI launcher unavailable")
@info "Running MPI smoke" section ranks
report = joinpath(test_directory, "support", "testset_report.jl")
run(`$launcher -n $ranks $(Base.julia_cmd()) --project=$(pwd()) $report $program $arguments`)
