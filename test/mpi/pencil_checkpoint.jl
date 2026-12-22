# The checkpoint files of the distributed models: how 4 ranks replace them, and which damaged
# files they refuse.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport
include("../support/pencil_fields.jl")

# A checkpoint in which each rank stores only a number.
const POLICY = (manifest = "manifest.ser", prefix = "_model_", tag = :model, label = "Model")

function read_manifest(path)
    record = EXT._pencil_checkpoint_manifest(path, POLICY)
    return EXT._pencil_checkpoint_saved_files(record, 4, POLICY)
end

function publish(directory, number; failure = :none)
    function rank_record(generation)
        failure === :interrupt && throw(InterruptException())
        if RANK == 2 && failure !== :none
            failure === :leftover && write(joinpath(directory, generation, "notes.txt"), "keep")
            error("disk full")
        end
        return (; rank = RANK, number)
    end
    manifest_record(generation, rank_files, rank_sha256) = (; generation, rank_files, rank_sha256)
    callbacks = (read_manifest, rank_record, manifest_record)
    return EXT._pencil_checkpoint_publish(callbacks..., directory, POLICY, MPI.COMM_WORLD)
end

"Return the record that this rank reads back from its file."
function stored(directory)
    comm, i = MPI.COMM_WORLD, RANK + 1
    record, location = EXT._pencil_checkpoint_open(read_manifest, directory, POLICY, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, "Model checkpoint", "read") do
        path = joinpath(location, record.rank_files[i])
        EXT._pencil_checkpoint_rank_state(path, record.rank_sha256[i], POLICY.label)
    end
end
holds(directory, number) = stored(directory) == (; rank = RANK, number)

"Call `f(directory)` with a new checkpoint that holds the number 1."
function with_checkpoint(f)
    return in_directory() do parent
        directory = joinpath(parent, "new", "directory")
        @test publish(directory, 1) == joinpath(realpath(directory), "manifest.ser")
        f(directory)
    end
end
generation(directory) = only(filter(isdir, readdir(directory; join = true)))

@testset "A new checkpoint replaces the old one only when all ranks have written theirs" begin
    with_checkpoint() do directory
        @test holds(directory, 1)
        publish(directory, 2)
        @test holds(directory, 2)
        listing = readdir(directory)
        @test length(listing) == 2 # The manifest and one directory.
        @test_throws on_rank(2, "disk full") publish(directory, 3; failure = :error)
        @test readdir(directory) == listing && holds(directory, 2)

        # A file that the save did not write is kept, and reported with the first error.
        failure = @test_throws CompositeException publish(directory, 3; failure = :leftover)
        messages = sprint.(showerror, failure.value.exceptions)
        @test occursin(on_rank(2, "disk full"), first(messages))
        @test occursin(on_rank(0, "not empty"), last(messages))
        @test holds(directory, 2)

        # After an interrupt no rank waits for the others to clean up.
        listing = readdir(directory)
        @test_throws InterruptException publish(directory, 3; failure = :interrupt)
        @test length(readdir(directory)) == length(listing) + 1 && holds(directory, 2)
    end
    with_checkpoint() do directory
        notes = joinpath(generation(directory), "notes.txt")
        RANK == 0 && write(notes, "keep")
        MPI.Barrier(MPI.COMM_WORLD)
        message = "Model checkpoint was published, but superseded-file cleanup failed"
        @test_throws message publish(directory, 2)
        @test holds(directory, 2)
        @test readdir(dirname(notes)) == ["notes.txt"]
    end
end

@testset "All ranks must use the same directory" begin
    with_checkpoint() do directory
        with_checkpoint() do other
            differs = on_rank(1, "configuration differs")
            @test_throws differs publish(faulty(other, directory), 2)
            @test_throws differs stored(faulty(other, directory))
            @test holds(directory, 1) && holds(other, 1)
        end
    end
end

# Move a file or a directory and leave a link in its place.
relink(path) = (mv(path, path * ".moved"); symlink(path * ".moved", path))
manifest(directory) = joinpath(directory, "manifest.ser")
second_file(directory) = joinpath(generation(directory), "rank_000002.ser") # That of rank 1.
changed(changes) = record -> merge(record, changes)

@testset "Damaged files are neither read nor replaced" begin
    envelope(changes) = path -> serialize(path, merge(deserialize(path), changes))
    record(change) = path -> change_manifest(change, path)
    # All ranks read the manifest of a checkpoint, but only rank 0 checks it before a save.
    manifests = [
        (message, on_rank(0, message), manifest, damage) for (message, damage) in [
            "manifest must be an ordinary file" => relink,
            "contains unsupported fields" => envelope((; extra = 1)),
            "missing required fields" =>
                path -> serialize(path, (; a = 1, b = 2, c = 3, d = 4)),
            "unsupported Model manifest envelope" => envelope((; schema = 2)),
            "unsupported Model manifest envelope" => envelope((; model = :other)),
            "unsupported Model manifest envelope" => envelope((; payload = "")),
            "Model manifest checksum mismatch" => envelope((; sha256 = "")),
            "expected NamedTuple" => record(Tuple),
            "file names must be strings" => record(changed((; generation = 1))),
            "must be relative" => record(changed((; generation = "_model_/a"))),
            "invalid Model checkpoint generation" => record(changed((; generation = "other"))),
            "invalid Model checkpoint generation" =>
                record(changed((; generation = "_model_"))),
            "canonical ordered rank filenames" => record(changed((; rank_files = ("a", "b")))),
            "one digest per saved rank" => record(changed((; rank_sha256 = ("", "", "")))),
            "one digest per saved rank" => record(changed((; rank_sha256 = ["", "", "", ""]))),
        ]
    ]
    nowhere = record(changed((; generation = "_model_missing")))
    no_directory = "generation must be an ordinary directory"
    no_file = on_rank(1, "rank file must be an ordinary file")
    other_bytes = on_rank(1, "Model rank checksum mismatch")
    superseded = on_rank(0, "superseded Model checkpoint rank checksum mismatch")
    extend(path) = open(file -> write(file, 0x00), path; append = true)
    files = [
        (no_directory, no_directory, manifest, nowhere),
        (no_directory, no_directory, generation, relink),
        (no_file, no_file, second_file, relink),
        (no_file, no_file, second_file, rm),
        (other_bytes, superseded, second_file, extend),
    ]
    for (reading, replacing, place, damage) in Iterators.flatten((manifests, files))
        with_checkpoint() do directory
            RANK == 0 && damage(place(directory))
            MPI.Barrier(MPI.COMM_WORLD)
            listing = readdir(directory)
            @test_throws reading stored(directory)
            @test_throws replacing publish(directory, 2)
            @test readdir(directory) == listing
        end
    end
    in_directory() do directory
        @test_throws "manifest must be an ordinary file" stored(directory)
        # A new manifest must not be written through a link that leads nowhere.
        RANK == 0 && symlink("elsewhere", manifest(directory))
        MPI.Barrier(MPI.COMM_WORLD)
        @test_throws on_rank(0, "manifest must be an ordinary file") publish(directory, 1)
    end
end

# A model with an electron and an ion on each rank.
function plasma()
    species = map([-1, 1]) do q
        ps = ParticleSet{3,Float64}(1; q, m = 2 + q)
        foreach((x, start) -> x .= start, ps.x, (1.2, 2 * (RANK % 2) + 0.6, 2 * (RANK ÷ 2) + 0.7))
        ps.v[1] .= q / 8
        ps
    end
    grid = distributed_fourier_grid((4, 4, 4), (4.0, 4.0, 4.0))
    model = distributed_electrostatic_pic(grid, species; grid_dc = :project)
    return init_espic!(model, species)
end

# The common checks of the particle models, which the electrostatic one stands for.
@testset "The files of a particle model must fit the model and each other" begin
    fields(changes) = r -> merge(r, (; fields = merge(r.fields, changes)))
    species(change) = r -> merge(r, (; species = change(r.species)))
    ion(change) = species(((electron, ion),) -> [electron, change(ion)])
    moved(ps) = merge(ps, (; x = (ps.x[1], mod.(ps.x[2] .+ 2, 4), ps.x[3])))
    refused = [
        "contains unsupported fields" => changed((; extra = 1)),
        "checkpoint rank mismatch" => changed((; rank = 0)),
        "phase differs from the manifest" => changed((; step = 2)),
        "neutrality does not match the model" => changed((; neutrality = :neutralize)),
        "nranks does not match the model" => changed((; nranks = 4.0)),
        "logical_ranges differs" => changed((; logical_ranges = ((1, 4), (1, 2), (1, 2)))),
        "permutation differs" => changed((; permutation = (1.0, 2.0, 3.0))),
        "contains unsupported fields" => fields((; extra = 1)),
        "requires ordinary Array fields" => fields((; rho = 1)),
        "parent-array shape mismatch" => fields((; rho = zeros(1, 1, 1))),
        "fields must be finite" => fields((; rho = fill(NaN, 4, 2, 2))),
        "requires ordinary Array fields" => fields((; E = ())),
        "one ordered record per species" => species(Tuple),
        "one ordered record per species" => species(records -> records[1:1]),
        "contains unsupported fields" => ion(changed((; extra = 1))),
        "requires particles in Vectors" =>
            ion(ps -> merge(ps, (; weight = view(ps.weight, :)))),
        "particle q/m differs from the model" => ion(changed((; m = 2.0))),
        "not on its lower-cell anchor owner" => ion(moved),
        "must be independent" => species(((a, b),) -> [a, merge(b, (; a.weight))]),
    ]
    typed_clock = "requires the typed clock of an initialized model"
    refused_manifests = [
        "contains unsupported fields" => changed((; extra = 1)),
        "n does not match the model" => changed((; n = (4, 4, 5))),
        typed_clock => changed((; initialized = false)),
        typed_clock => changed((; primed = 1)),
        typed_clock => changed((; last_dt = 0.125f0)),
        typed_clock => changed((; time = 1)),
        typed_clock => changed((; step = 1.0)),
        "clock is invalid" => changed((; time = -1.0)),
        "clock is invalid" => changed((; time = Inf)),
        "clock is invalid" => changed((; step = -1)),
        "positive exactly when primed" => changed((; last_dt = 0.0)),
        "positive exactly when primed" => changed((; last_dt = Inf)),
        "positive exactly when primed" => changed((; primed = false)),
        "must have zero time and unprimed velocity" => changed((; step = 0)),
        "must have positive time and primed velocity" => changed((; last_dt = 1.0)),
        "half steps are not resolved" => changed((; last_dt = 5e-324)),
    ]
    # The last fault concerns the particles of all ranks together.
    refused = [
        [on_rank(1, message) => change for (message, change) in refused]
        "requires neutral total charge" => ion(ps -> merge(ps, (; weight = 2 .* ps.weight)))
    ]
    advance!(model) = step_espic!(model, model.owners, 1 / 8)
    check_restart(plasma, advance!; refused, refused_manifests)
    in_directory() do directory
        model = plasma()
        save(place) = save_mpi_checkpoint(place, model)
        load!(place; options...) = load_mpi_checkpoint!(model, place; options...)
        save(directory)
        check_inputs(
            on_rank(1, "must be a nonempty string") => () -> save(faulty("", directory)),
            on_rank(1, "must be a nonempty string") => () -> load!(faulty(:name, directory)),
            on_rank(1, "must be Bool") => () -> load!(directory; repartition = faulty(1, true)),
            on_rank(1, "configuration differs") => () -> load!(directory; repartition = RANK == 1),
        )
    end
end

@testset "The pencils of the saved ranks must divide the grid" begin
    pencils(y, z) = Tuple((1:4, a, b) for b in z for a in y)
    owned = pencils((1:2, 3:5), (1:2, 3:4))
    ranges(owned, nranks = 4) =
        EXT._pencil_checkpoint_source_ranges(owned, (4, 5, 4), nranks, "Model")
    with_last(pencil) = (Base.front(owned)..., pencil)
    @test ranges(owned) === owned
    check_inputs(
        "wrong shape or type" => () -> ranges(owned, 4.0),
        "wrong shape or type" => () -> ranges(owned, 3),
        "wrong shape or type" => () -> ranges(collect(owned)),
        "wrong shape or type" => () -> ranges(with_last((1:4, 3:5))),
        "complete x axis" => () -> ranges(with_last((1:3, 3:5, 3:4))),
        "exact ordered cover" => () -> ranges(pencils((1:3, 3:5), (1:2, 3:4))),
        "omit cells" => () -> ranges(pencils((1:2, 3:4), (1:2, 3:4))),
        "unique Cartesian cover" => () -> ranges(with_last(owned[1])),
        "unique Cartesian cover" => () -> ranges(Base.front(owned), 3),
    )
end
