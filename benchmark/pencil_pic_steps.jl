# Time and memory of a step of the distributed electrostatic and electromagnetic particle models on
# 1, 2, 4, ... ranks of one machine, with the serial models for comparison.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT benchmark/pencil_pic_steps.jl [CELLS]
#
# CELLS is the number of cells along each axis. `ms` is the median slowest-rank step time in
# milliseconds and `gc` is its collection time. `kb` is the smallest per-trial maximum allocation
# across ranks in decimal kilobytes. `most` is the largest particle count relative to the mean.
# `error` is the largest difference of a field from the serial model after all steps, relative to
# the largest value of that field. The last times belong to a checkpoint, its restart, the
# diagnostics and a new start. Times are observations without a gate.
using HybridPlasmaPIC, PencilArrays, PencilFFTs
using Random: Xoshiro
include("pencil_ranks.jl")

const CELLS = isempty(ARGS) ? 32 : parse(Int, only(ARGS))
const N, LENGTHS = (CELLS, CELLS, CELLS), (8.0, 8.0, 8.0)
const PER_CELL, SAMPLES, STEP = 8, 5, 1 / 64
const COUNT = PER_CELL * prod(N)

# The same thermal electrons on every rank, of which each rank keeps its part.
function electrons(comm)
    rng, ps = Xoshiro(1), ParticleSet{3,Float64}(COUNT; q = -1.0, m = 1.0)
    foreach(x -> x .= 8 .* rand(rng, COUNT), ps.x)
    foreach(v -> v .= randn(rng, COUNT) ./ 4, ps.v)
    ps.weight .= prod(LENGTHS) / COUNT
    keep = (MPI.Comm_rank(comm)+1):MPI.Comm_size(comm):COUNT
    return [HybridPlasmaPIC._subset_particles(ps, keep)]
end

# The started models with the functions for a step, a report and a new start. A uniform charge
# makes up for the electrons.
function start(electrostatic, electromagnetic, grid, species; options...)
    options = (; neutrality = :neutralize, options...)
    return (
        electrostatic = (
            init_espic!(electrostatic(grid, species[1]; options...), species[1]),
            step_espic!,
            electrostatic_diagnostics,
            init_espic!,
        ),
        electromagnetic = (
            init_empic!(electromagnetic(grid, species[2]; c = 4.0, options...), species[2]),
            step_empic!,
            electromagnetic_diagnostics,
            init_empic!,
        ),
    )
end

fields(model) = hasproperty(model, :B) ? (model.E, model.B) : (model.E,)

# Rank 0 keeps the fields of the serial models after all steps.
const EXPECTED = Dict{Symbol,Any}()
function field_error(name, model, comm)
    expected = MPI.bcast(get(EXPECTED, name, nothing), comm)
    return maximum(map((whole, part) -> relative_error(whole, part, comm), expected, fields(model)))
end

function measure(ranks, models, species, comm)
    for ((name, (model, advance!, diagnose, start!)), own) in zip(pairs(models), species)
        sample = observe(() -> advance!(model, own, STEP), comm; samples = SAMPLES)
        most = MPI.Allreduce(nparticles(only(own)), max, comm) * MPI.Comm_size(comm) / COUNT
        us = 1e3 * sample.ms / COUNT
        # The service timings below reload and reinitialize these arrays in place.
        ranks === :serial && (EXPECTED[name] = deepcopy(fields(model)))
        error = ranks === :serial ? 0.0 : field_error(name, model, comm)
        path(directory) = joinpath(directory, "state")
        save, load! = if ranks === :serial
            directory -> save_checkpoint(path(directory), model, own),
            directory -> load_checkpoint!(model, own, path(directory))
        else
            directory -> save_mpi_checkpoint(directory, model),
            directory -> load_mpi_checkpoint!(model, directory)
        end
        report, restart = () -> diagnose(model, own), () -> start!(model, own)
        service = observe_service(save, load!, report, restart, comm; samples = SAMPLES)
        size = (cells = CELLS, particles = COUNT)
        show_row(comm; name, ranks, size..., sample..., us, most, error, service...)
    end
    return nothing
end

MPI.Init()
for_rank_counts() do comm
    ranks, species = MPI.Comm_size(comm), [electrons(comm) for _ = 1:2]
    if ranks == 1
        own = deepcopy(species)
        models = start(ElectrostaticPIC, EMPIC, FourierGrid(N, LENGTHS), own)
        measure(:serial, models, own, comm)
    end
    grid, divided = distributed_fourier_grid(N, LENGTHS; comm), (; grid_dc = :project)
    models = start(distributed_electrostatic_pic, distributed_empic, grid, species; divided...)
    measure(ranks, models, species, comm)
end
