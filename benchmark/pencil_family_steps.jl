# Time and memory of three kinds of distributed models on 1, 2, 4, ... ranks of one machine: those
# with Coulomb collisions, the model between two walls and electromagnetic waves in vacuum.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT benchmark/pencil_family_steps.jl
#
# Each row gives the time of a step on the slowest rank, its garbage collection time `gc`,
# the least peak allocation across ranks in kB and the times of a checkpoint, its restart,
# the diagnostics and a new start.
# `error` is the largest difference of a field from the run on one rank after all steps, relative
# to the largest value of that field. The last two models have no new start in place. The names of
# the splits tell where the collisions act. Times are observations without a gate.
# pencil_pic_steps.jl and pencil_hybrid_step.jl measure the models without collisions.
#
# The argument `streams` compares instead a step with each of the two generators of random numbers.
#
# The arguments `layouts NAME` time the same model through live and checkpoint repartition.
# `weak NAME` compares steps before and after rebalancing at the launched rank count.
# NAME is electrostatic, electromagnetic or hybrid. See pencil_collision_layouts.jl.
#
# The arguments `profile NAME SPLIT` show instead where the steps of one of the models with
# collisions spend their time on the first rank, while all ranks share the model.
using HybridPlasmaPIC, PencilArrays, PencilFFTs, Profile
using Random: Xoshiro
include("pencil_ranks.jl")

const N, LENGTHS = (16, 16, 16), (8.0, 8.0, 8.0)
const SAMPLES, STEP = 3, 1 / 128
const UNITS = (epsilon0 = 1.0, weight_to_number = 1.0)
const RATES = (; UNITS..., coulomb_log = fill(10.0, 2, 2), collision_seed = 1, dt = STEP)
# Charge, mass and markers per cell. Each species represents unit number density.
const ELECTRON_PLASMA = ((-1.0, 1.0, 4), (1.0, 16.0, 4))
const ION_PLASMA = ((1.0, 1.0, 4), (2.0, 4.0, 2))

# The same two thermal species on every rank, of which each rank keeps its part.
function plasma(comm, charges; lengths = LENGTHS, cells = N)
    return map(enumerate(charges)) do (s, (q, m, per_cell))
        rng, count = Xoshiro(s), per_cell * prod(cells)
        ps = ParticleSet{3,Float64}(count; q, m)
        load_lattice!(ps, (0.0, 0.0, 0.0), lengths, (per_cell * cells[1], Base.tail(cells)...))
        foreach(v -> v .= randn(rng, count) ./ 4sqrt(m), ps.v)
        ps.weight .= prod(lengths) / count
        assign_global_particle_ids!(ps; species = s)
        keep = (MPI.Comm_rank(comm)+1):MPI.Comm_size(comm):count
        return HybridPlasmaPIC._subset_particles(ps, keep)
    end
end

pencils(comm) = distributed_fourier_grid(N, LENGTHS; comm)

function electrostatic(
    comm,
    split_policy;
    grid = pencils(comm),
    species = plasma(comm, ELECTRON_PLASMA; cells = grid.n, lengths = grid.L),
    options...,
)
    inner = distributed_electrostatic_pic(grid, species; grid_dc = :project)
    model = distributed_collisional_electrostatic_pic(
        inner,
        species;
        RATES...,
        split_policy,
        options...,
    )
    return model, electrostatic_diagnostics
end
function electromagnetic(
    comm,
    split_policy;
    grid = pencils(comm),
    species = plasma(comm, ELECTRON_PLASMA; cells = grid.n, lengths = grid.L),
    options...,
)
    inner = distributed_empic(grid, species; grid_dc = :project, c = 4.0)
    model = distributed_collisional_empic(inner, species; RATES..., split_policy, options...)
    return model, electromagnetic_diagnostics
end
function hybrid(
    comm,
    split;
    grid = pencils(comm),
    species = plasma(comm, ION_PLASMA; cells = grid.n, lengths = grid.L),
    options...,
)
    physics = HybridModel(TransportElectrons(5 / 3); nfloor = 0.05, η = 0.01)
    inner = distributed_hybrid(grid, species, physics)
    foreach((B, value) -> fill!(parent(B), value), inner.fields.B, (0.5, 0.0, 0.5))
    fill!(parent(inner.fields.pe), 0.3)
    model = distributed_collisional_hybrid(inner, species; RATES..., split, options...)
    return model, hybrid_diagnostics
end
const FAMILIES = (
    (:electrostatic, electrostatic, (:field_then_coulomb, :coulomb_verlet_coulomb)),
    (:electromagnetic, electromagnetic, (:field_then_coulomb, :coulomb_field_coulomb)),
    (:hybrid, hybrid, (:field_then_coulomb, :coulomb_field_coulomb)),
)
# The fields that each model carries, as groups with one unit.
fields(name, inner) =
    name == :electrostatic ? (inner.E,) :
    name == :electromagnetic ? (inner.E, inner.B) :
    (inner.fields.B, inner.fields.E, (inner.fields.n,), (inner.fields.pe,))

# The first rank keeps the fields of the runs on one rank after all steps.
const EXPECTED = Dict{Tuple{Symbol,Symbol},Any}()
function field_error(name, split, vectors, comm)
    if MPI.Comm_size(comm) == 1
        EXPECTED[name, split] =
            map(vector -> map(a -> Array(PencilArrays.global_view(a)), vector), vectors)
    end
    expected = MPI.bcast(get(EXPECTED, (name, split), nothing), comm)
    return maximum(map((whole, part) -> relative_error(whole, part, comm), expected, vectors))
end

function measure(name, split, build, comm)
    model, diagnose = build(comm, split)
    init!(model, model.species)
    sample = observe(() -> step!(model, model.species, STEP), comm; samples = SAMPLES)
    error = field_error(name, split, fields(name, model.inner), comm)
    service = observe_service(
        directory -> save_mpi_checkpoint(directory, model),
        directory -> load_mpi_checkpoint!(model, directory),
        () -> diagnose(model, model.species),
        () -> init!(model, model.species),
        comm;
        samples = SAMPLES,
    )
    show_row(comm; name, split, ranks = MPI.Comm_size(comm), sample..., error, service...)
    return nothing
end

# The models take their steps in turn, so changes of the machine's speed affect both of them.
function compare_streams(name, split, build, comm)
    streams =
        (philox = :philox4x32_10_cell_channel_counter_v1, sha = :sha256_cell_channel_counter_v1)
    models = map(streams) do collision_stream
        model, _ = build(comm, split; collision_stream)
        init!(model, model.species)
    end
    rounds = map(1:5) do _
        map(model -> observe(() -> step!(model, model.species, STEP), comm; samples = 1).ms, models)
    end
    times = map(name -> sort!(getproperty.(rounds, name))[3], (philox = :philox, sha = :sha))
    show_row(comm; name, split, ranks = MPI.Comm_size(comm), times...)
    return nothing
end

# Kinetic ions between two walls. The electrons conduct heat along the field.
function measure_walls(comm)
    nodes = (N[1] + 1, N[2], N[3])
    op = distributed_mixed_shock_operators(nodes, LENGTHS; comm)
    field(value) = fill!(distributed_field(op), value)
    sim = distributed_mixed_hall_pic(
        op,
        HybridModel(EvolvingElectrons(5 / 3); nfloor = 0.05),
        plasma(comm, ION_PLASMA),
        map(field, (0.5, 0.0, 0.5));
        pressure = field(0.3),
        electron_inflow_pressure = (0.3, 0.3),
        electron_conductivity = (0.05, 0.01, 0.01),
        ion_boundary = (:specular, :specular),
        max_levels = 3,
        field_rtol = 1e-6,
        pressure_rtol = 1e-4,
    )
    state() = mixed_hall_pic_state(sim)
    vectors() = (state().fields.B, (state().fields.n,), (state().fields.pe,))
    measure_other(:walls, sim, () -> step!(sim, STEP), state, vectors, comm)
    return nothing
end

# A wave of the fields without particles.
function measure_vacuum(comm)
    model = distributed_maxwell_vacuum(pencils(comm))
    electric = PencilArrays.global_view(model.fields.E[1])
    for I in CartesianIndices(electric)
        electric[I] = cospi(2 * (I[2] - 1) / N[2])
    end
    advance!() = step_maxwell!(model, STEP)
    vectors() = (model.fields.E, model.fields.B)
    diagnose() = distributed_maxwell_diagnostics(model)
    measure_other(:vacuum, model, advance!, diagnose, vectors, comm)
    return nothing
end

function measure_other(name, model, advance!, diagnose, vectors, comm)
    sample = observe(advance!, comm; samples = SAMPLES)
    error = field_error(name, :none, vectors(), comm)
    service = observe_service(
        directory -> save_mpi_checkpoint(directory, model),
        directory -> load_mpi_checkpoint!(model, directory),
        diagnose,
        () -> nothing,
        comm;
        samples = SAMPLES,
    )
    ranks = MPI.Comm_size(comm)
    show_row(comm; name, split = :none, ranks, sample..., error, Base.front(service)...)
    return nothing
end

# Every rank takes the same number of steps, because each step needs all of them.
function profile(name, split, comm; steps = 100)
    build = only(build for (family, build, splits) in FAMILIES if family == name && split in splits)
    model, _ = build(comm, split)
    init!(model, model.species)
    advance!() = foreach(_ -> step!(model, model.species, STEP), 1:steps)
    step!(model, model.species, STEP)
    MPI.Comm_rank(comm) == 0 || return advance!()
    Profile.init(; n = 10^7, delay = 0.002)
    Profile.@profile advance!()
    Profile.print(; format = :flat, sortedby = :count, mincount = 100, noisefloor = 2)
    return nothing
end

MPI.Init()
if isempty(ARGS)
    for_rank_counts() do comm
        for (name, build, splits) in FAMILIES, split in splits
            measure(name, split, build, comm)
        end
        measure_walls(comm)
        measure_vacuum(comm)
    end
elseif ARGS == ["streams"]
    for_rank_counts() do comm
        for (name, build, splits) in FAMILIES, split in splits
            compare_streams(name, split, build, comm)
        end
    end
elseif length(ARGS) == 3 && ARGS[1] == "profile"
    profile(Symbol(ARGS[2]), Symbol(ARGS[3]), MPI.COMM_WORLD)
elseif length(ARGS) == 2 && ARGS[1] in ("layouts", "weak")
    include("pencil_collision_layouts.jl")
    measure_layouts(Symbol(ARGS[2]); paired = ARGS[1] == "weak")
else
    error("Usage: pencil_family_steps.jl [streams | profile NAME SPLIT | layouts NAME | weak NAME]")
end
