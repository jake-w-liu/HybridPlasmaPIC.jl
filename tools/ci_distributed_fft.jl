# Private CI launcher; scientific tests remain in test/.
using Pkg

length(ARGS) == 3 || error("Usage: ci_distributed_fft.jl MODE ENVIRONMENT RANKS")
mode, environment, rank_text = ARGS
const EXTENDED_GROUPS = Dict(
    "models-extended" => String[],
    "models-extended-collisional" => ["collisional"],
    "models-extended-mixed-hall-fields" => ["mixed-hall-fields"],
    "models-extended-mixed-hall-controller" => ["mixed-hall-controller"],
    "models-extended-mixed-hall-boundaries" => ["mixed-hall-boundaries"],
    "models-extended-other" => ["other"],
)
mode in ("prepare", "core", "metadata", "models", keys(EXTENDED_GROUPS)...) ||
    error("Unsupported distributed FFT mode: $mode")
ranks = tryparse(Int, rank_text)
ranks in (2, 4, 8) || error("Unsupported MPI rank count: $rank_text")
environment = abspath(environment)
repository = realpath(joinpath(@__DIR__, ".."))

if mode == "prepare"
    Pkg.activate(environment)
    Pkg.develop(path = repository)
    Pkg.add(["MPI", "FFTW", "PencilArrays", "PencilFFTs"])
else
    isfile(joinpath(environment, "Project.toml")) || error("Missing prepared project")
    isfile(joinpath(environment, "Manifest.toml")) || error("Missing prepared manifest")
    Pkg.activate(environment)
    import MPI

    launcher = MPI.mpiexec()
    launcher === nothing && error("MPI launcher unavailable")
    filename = if mode == "core"
        "test_distributed_fft_core.jl"
    elseif mode == "metadata"
        "test_distributed_metadata_alias.jl"
    elseif haskey(EXTENDED_GROUPS, mode)
        "test_distributed_models_extended.jl"
    else
        "test_distributed_models_core.jl"
    end
    script = joinpath(repository, "test", filename)
    group = get(EXTENDED_GROUPS, mode, String[])
    # SIGQUIT makes Julia print the stack of a rank that exceeds the limit in seconds.
    limit = get(ENV, "MPI_RANK_TIMEOUT", "")
    guard = isempty(limit) ? String[] : ["timeout", "--signal=QUIT", "--kill-after=60", limit]
    report = joinpath(repository, "test", "support", "testset_report.jl")
    julia = `$(Base.julia_cmd()) --project=$environment`
    command = `$launcher -n $ranks $guard $julia $report $script $group`
    println("Distributed FFT MPI command: ", command.exec)
    run(command)
end
