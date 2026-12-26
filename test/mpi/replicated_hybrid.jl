# The hybrid model with replicated fields: each of 4 ranks holds all cells and some ions.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport
import MPI

ensure_mpi_initialized!()
const RANK = mpi_comm_rank()
const CTX = create_cartesian_communicator(LogicalRankLayout((4,)))
const NODES = (0:7) ./ 4 # One period of cospi and sinpi over the 8 cells.

hybrid(closure::ElectronClosure) = hybrid(HybridModel(closure))
function hybrid(model)
    st = HybridStepper(FourierGrid((8,), (8.0,)), model, CIC(), 0)
    st.fields.B[1] .= 1
    st.fields.B[2] .= 0.1 .* cospi.(NODES)
    st.fields.B[3] .= 0.1 .* sinpi.(NODES)
    st.fields.pe .= 0.2 .+ 0.02 .* cospi.(NODES)
    return st
end

# Two kinds of ions, which carry half of the charge each. The first three ranks share them,
# so the last rank starts empty. The serial run has all of them.
function ions(serial = false)
    return map(1:2) do s
        ids = [id for id = 1:16s if serial || mod(id, 3) == RANK]
        ps = ParticleSet{1,Float64}(length(ids); q = s, m = s^2)
        ps.id .= ids
        ps.tag .= 100s .+ ids
        ps.x[1] .= (ids .- 0.5) ./ 2s
        ps.weight .= (1 .+ 0.1 .* cospi.(ps.x[1] ./ 4)) ./ 4s^2
        foreach(c -> ps.v[c] .= 0.1 .* sinpi.(ps.x[1] ./ 4 .+ c), 1:3)
        ps
    end
end

in_views(ps) = ParticleSet{1,Float64}(
    map(a -> view(a, :), ps.x),
    map(a -> view(a, :), ps.v),
    view(ps.weight, :),
    view(ps.id, :),
    view(ps.tag, :),
    ps.q,
    ps.m,
)

@testset "Four ranks follow the serial run" begin
    agree(a, b) = isapprox(a, b; rtol = 0, atol = 256eps()) # Only the sums differ in order.
    populations(ps) = ps isa ParticleSet ? (ps,) : ps
    for (closure, select, migrate_particles) in (
        (IsothermalElectrons(0.1), first, true),
        (EvolvingElectrons(5 / 3), species -> in_views.(species), false),
        # The friction with the electrons needs the ions of all ranks.
        (HybridModel(IsothermalElectrons(0.1); η = 0.05), identity, true),
        (CoulombHybridModel(IsothermalElectrons(0.1); resistivity = 0.002), first, true),
    )
        serial, whole = hybrid(closure), select(ions(true))
        st, held = hybrid(closure), select(ions())
        init!(serial, whole)
        mpi_init!(st, held, CTX)
        for (dt, NB) in ((0.1, 1), (0.2, 2))
            step!(serial, whole, dt; NB)
            # All ranks agree on the count even when one uses a wider type.
            cycles = RANK == 1 ? big(NB) : NB
            mpi_step!(st, held, CTX, dt; NB = cycles, migrate_particles)
        end
        @test (st.time[], st.step[], st.last_dt[]) == (serial.time[], 2, 0.2)
        for name in (:n, :pe)
            @test agree(getfield(st.fields, name), getfield(serial.fields, name))
        end
        for name in (:ui, :E, :B)
            @test all(agree.(getfield(st.fields, name), getfield(serial.fields, name)))
        end
        for (ps, all_ions) in zip(populations(held), populations(whole))
            holders = zeros(Int, nparticles(all_ions))
            holders[ps.id] .+= 1
            @test all(==(1), MPI.Allreduce(holders, +, CTX.comm))
            @test agree(ps.x[1], all_ions.x[1][ps.id])
            @test all(agree(ps.v[c], all_ions.v[c][ps.id]) for c = 1:3)
            @test (ps.weight, ps.tag) == (all_ions.weight[ps.id], all_ions.tag[ps.id])
            owners = [rank_of_position((x,), st.g, CTX.layout) for x in ps.x[1]]
            @test !migrate_particles || all(==(CTX.logical_rank), owners)
        end
    end
end

# Each rank holds one ion of either kind in the first cell, so every sum is exact.
@testset "Moments add the ions of all ranks before the density floor" begin
    g = FourierGrid((4,), (4.0,))
    fields = HybridStepper(g, HybridModel(IsothermalElectrons(0.1)), CIC(), 0).fields
    species = map(1:2) do s
        ps = ParticleSet{1,Float64}(1; q = s, m = s)
        ps.x[1] .= 0
        ps.weight .= 1 / 8s
        foreach(c -> ps.v[c] .= (RANK + 1) * s * c, 1:3)
        ps
    end
    # The charge density is 4 * (1/8 + 2/16) and the flux 10c * (1/8 + 2/16 * 2). A single
    # population counts its ions instead: density 4/16 and flux 10c * 2/16.
    for (populations, density, flux) in ((species, 1, 15 / 4), (species[2], 1 / 4, 5 / 4)),
        floor in (1 / 8, 2),
        work in (nothing, zeros(populations isa ParticleSet ? 1 : 2))

        mpi_compute_moments!(fields, populations, g, CIC(), floor, CTX; work)
        @test fields.n == [density, 0, 0, 0]
        @test all(fields.ui[c] == [c * flux / max(density, floor), 0, 0, 0] for c = 1:3)
    end
    before = contents(fields, species)
    moments(populations, floor; work = nothing) =
        mpi_compute_moments!(fields, populations, g, CIC(), floor, CTX; work)
    short = zeros(RANK == 1 ? 0 : 2)
    check_inputs(
        on_rank(1, "nfloor") => () -> moments(species, Int(RANK != 1)),
        on_rank(1, "nfloor") => () -> moments(species[1], Int(RANK != 1)),
        on_rank(1, "must equal particle count 2") => () -> moments(species, 1; work = short),
        "matching moment configuration" => () -> moments(species, RANK == 1 ? 1 : 2),
        "matching moment configuration" => () -> moments(RANK == 1 ? species[1] : species, 1),
        "matching population counts" => () -> moments(species[1:(RANK == 1 ? 1 : 2)], 1),
    )
    @test isempty(differences(contents(fields, species), before))
end

function start()
    st, species = hybrid(EvolvingElectrons(5 / 3)), ions()
    mpi_init!(st, species, CTX)
    return st, species
end

@testset "A failure on one rank changes no rank" begin
    # The first ones are found before the step and the last one by the pressure equation.
    for (message, damage!) in (
        on_rank(1, "velocity component 3 must be finite") => (st, s) -> s[1].v[3][1] = NaN,
        on_rank(1, "pressure must be finite and nonnegative") => (st, s) -> st.fields.pe[1] = -1,
        "matching population counts" => (st, s) -> pop!(s),
        "matching ordered species charge and mass" => (st, s) -> reverse!(s),
        "matching step counts" => (st, s) -> (st.step[] = 1; st.time[] = st.last_dt[] = 0.1),
        "matching clock history and density floor" => (st, s) -> st.time[] = 0.1,
        on_rank(1, "subcycle 1") => (st, s) -> st.fields.pe .= 1e-8 .+ (NODES .== 1),
    )
        st, species = start()
        RANK == 1 && damage!(st, species)
        state() = contents(st.fields, species, st.time, st.step, st.last_dt)
        before = state()
        @test_throws message mpi_step!(st, species, CTX, 0.1)
        @test isempty(differences(state(), before))
    end
end

@testset "Ranks that disagree on the call change nothing" begin
    st, species = start()
    state() = contents(st.fields, species, st.time, st.step, st.last_dt)
    before = state()
    step(dt = 0.1; options...) = mpi_step!(st, species, CTX, dt; options...)
    check_inputs(
        on_rank(1, "requires NB >= 1") => () -> step(; NB = Int(RANK != 1)),
        on_rank(1, "nonzero dt must survive") => () -> step(RANK == 1 ? big"1e-400" : 0),
        "model, shape and step settings" => () -> step(RANK == 1 ? 0 : 0.1),
        "model, shape and step settings" => () -> step(; migrate_particles = RANK == 1),
        "disable migration to use views" => () -> mpi_step!(st, in_views.(species), CTX, 0.1),
        "initial grid, model, shape and populations" =>
            () -> mpi_init!(st, RANK == 1 ? species[1] : species, CTX),
    )
    @test step(0) === st
    @test isempty(differences(state(), before))

    # The gradient of this pressure exceeds the largest number.
    RANK == 1 && (st.fields.pe .= floatmax() / 2 .* (1 .+ sinpi.(3 .* NODES)))
    before = state()
    @test_throws on_rank(1, "finite") mpi_init!(st, species, CTX)
    @test isempty(differences(state(), before))

    # A single population has a weight check of its own.
    other, ps = hybrid(IsothermalElectrons(0.1)), first(species)
    RANK == 1 && (ps.weight[1] = Inf)
    before = contents(other.fields, ps, other.step)
    @test_throws on_rank(1, "weights must be finite") mpi_step!(other, ps, CTX, 0.1)
    @test isempty(differences(contents(other.fields, ps, other.step), before))
end

@testset "A restart continues every rank bit for bit" begin
    advance!(st, held, ctx) = mpi_step!(st, held, ctx, 0.1)
    check_restart(() -> (start()..., CTX), advance!)
    late = on_rank(1, "time 9.0 ≠ manifest 0.1")
    refused = [late => state -> merge(state, (; time = 9.0))]
    check_restart(advance!; refused) do
        st, ps = hybrid(IsothermalElectrons(0.1)), first(ions())
        mpi_init!(st, ps, CTX)
        return st, ps, CTX
    end
end

# On rank 2 this closure can fail while its file is written, and leave another file behind.
struct Obstructed <: HybridPlasmaPIC.ElectronClosure end
const PENDING = Ref("")
function Serialization.serialize(io::Serializer{IOStream}, closure::Obstructed)
    if !isempty(PENDING[])
        write(joinpath(only(readdir(PENDING[]; join = true)), "notes.txt"), "keep")
        error("disk full")
    end
    return invoke(serialize, Tuple{AbstractSerializer,Any}, io, closure)
end

@testset "A failed save keeps the previous checkpoint" begin
    # The saved states differ in their time only.
    st, species = hybrid(Obstructed()), ions()
    save(directory) = save_mpi_checkpoint(directory, st, species, CTX)
    load!(directory) = load_mpi_checkpoint!(st, species, directory, CTX)
    in_directory() do directory
        save(directory)
        old = only(filter(isdir, readdir(directory; join = true)))
        listing = readdir(directory)

        # Rank 2 cannot write its file, because it looks for the directory elsewhere.
        st.time[] = 1
        place = RANK == 2 ? joinpath(directory, "missing") : directory
        @test_throws on_rank(2, "missing") save(place)
        @test readdir(directory) == listing
        load!(directory)
        @test st.time[] == 0

        # The new checkpoint is complete, although the old one cannot be removed.
        RANK == 0 && write(joinpath(old, "notes.txt"), "keep")
        st.time[] = 2
        @test_throws "was published, but superseded-file cleanup failed" save(directory)
        @test readdir(old) == ["notes.txt"]
        st.time[] = 0
        load!(directory)
        @test st.time[] == 2

        # Without agreement nothing is loaded, and nothing is written.
        other = in_directory(identity)
        st.time[] = 3
        save(other)
        @test_throws on_rank(1, "manifests differ") load!(RANK == 1 ? directory : other)
        @test st.time[] == 3
        listing = readdir(other)
        RANK == 1 && (st.time[] = 4)
        @test_throws "matching checkpoint configuration and clock" save(other)
        st.time[] = 3
        RANK == 1 && reverse!(species)
        @test_throws "matching checkpoint ordered charge and mass" save(other)
        RANK == 1 && pop!(species)
        @test_throws "matching checkpoint population counts" save(other)
        @test readdir(other) == listing
    end
end

@testset "A save does not remove files behind a link" begin
    in_directory() do directory
        save() = save_mpi_checkpoint(directory, hybrid(Obstructed()), ions(), CTX)
        save()
        if RANK == 0
            old = only(filter(isdir, readdir(directory; join = true)))
            mv(old, old * ".moved")
            symlink(old * ".moved", old)
        end
        MPI.Barrier(MPI.COMM_WORLD)
        listing = readdir(directory)
        @test_throws on_rank(0, "must not be a symbolic link") save()
        @test readdir(directory) == listing
    end
end

@testset "A failed save whose files cannot be removed reports both errors" begin
    in_directory() do directory
        st, species = hybrid(Obstructed()), ions()
        RANK == 2 && (PENDING[] = directory)
        failure = @test_throws CompositeException save_mpi_checkpoint(directory, st, species, CTX)
        PENDING[] = ""
        messages = sprint.(showerror, failure.value.exceptions)
        @test occursin(on_rank(2, "disk full"), first(messages))
        @test occursin(on_rank(0, "not empty"), last(messages))
    end
end
