using HybridPlasmaPIC, FFTW, LinearAlgebra, Serialization
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
const directory = only(ARGS)
const driver = joinpath(pwd(), "benchmark/ionizing_electrostatic.jl")
Base.include_string(@__MODULE__, first(split(read(driver, String), "cost(sample) =")), driver)
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function evaluate(name)
    path = joinpath(directory, string(name))
    original = deserialize(path)
    diagnostic = deserialize(path * ".diagnostics")
    subsequent = deserialize(path * ".next")
    for trial = 0:13
        made = @timed build(name)
        model = made.value
        restored = @timed load_checkpoint!(model..., path)
        @assert same(original, HybridPlasmaPIC._checkpoint_state(model...))
        report = @timed electrostatic_diagnostics(model...)
        @assert same(diagnostic, report.value)
        continued = @timed step!(model..., STEP)
        @assert same(subsequent, HybridPlasmaPIC._checkpoint_state(model...))
        iszero(trial) && continue
        row = Any[name, trial]
        for t in (made, restored, report, continued)
            push!(row, 1e3 * t.time, t.bytes, 1e3 * t.gctime)
        end
        push!(row, Sys.maxrss())
        println(join(row, '\t'))
        flush(stdout)
    end
end
println(
    "model\ttrial\tsetup\tallocation\tgc\tload\tallocation\tgc\tdiagnostics\tallocation\tgc\tstep_after_load\tallocation\tgc\tpeak",
)
foreach(
    evaluate,
    (
        :gas,
        :moving_cells,
        :warm_cells,
        :moving_warm_cells,
        :elastic,
        :atoms,
        :mixed_atoms,
        :atoms_on_paths,
    ),
)
