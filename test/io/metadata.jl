# The description of a run and the container that protects a saved state against damage.
using HybridPlasmaPIC, Test, Main.TestSupport
using Dates, Serialization
using HybridPlasmaPIC.SHA: sha256

@testset "A record describes the code, the machine and the run" begin
    root = pkgdir(HybridPlasmaPIC)
    digest(name) = bytes2hex(sha256(read(joinpath(root, name))))
    before = floor(now(UTC), Second)
    meta = capture_metadata(; rng_seed = typemin(Int))
    @test meta.git_commit == readchomp(`git -C $root rev-parse HEAD`)
    @test meta.julia_version == string(VERSION)
    @test meta.project_hash == digest("Project.toml")
    present = isfile(joinpath(root, "Manifest.toml"))
    @test meta.manifest_hash == (present ? digest("Manifest.toml") : "absent")
    @test HybridPlasmaPIC._file_content_hash("no such file") == "absent"
    @test meta.rng_seed == typemin(Int)
    @test meta.normalization == "Omega_ci"
    @test isempty(meta.filter_desc * meta.boundary_desc * meta.diagnostic_desc)
    @test before <= DateTime(chopsuffix(meta.timestamp, "Z")) <= now(UTC)
    @test meta.backend == "CPU"
    @test meta.hardware == "$(first(Sys.cpu_info()).model) x$(Sys.CPU_THREADS)"
    @test meta.rank_layout == "serial;ranks=1;dims=(1);coords=(0);periodic=false"

    given = (
        rng_seed = 7,
        normalization = "SI",
        filter_desc = "none",
        boundary_desc = "open",
        diagnostic_desc = "energy",
        timestamp = "yesterday",
        rank_layout = "mpi;ranks=4",
    )
    # Without the program `git`, the commit is unknown.
    described = withenv(() -> capture_metadata(; given...), "PATH" => "")
    @test described.git_commit == "unknown"
    @test all(getfield(described, name) == value for (name, value) in pairs(given))
    check_inputs(
        "must fit in Int" => () -> capture_metadata(; rng_seed = big(typemax(Int)) + 1),
        "must fit in Int" => () -> capture_metadata(; rng_seed = big(typemin(Int)) - 1),
    )
end

@testset "Metadata discovers a checkout on each archive" begin
    root = pkgdir(HybridPlasmaPIC)
    gitdir = readchomp(`git -C $root rev-parse --absolute-git-dir`)
    head = readchomp(`git -C $root rev-parse HEAD`)
    commit = HybridPlasmaPIC._metadata_git_commit
    @test commit(joinpath(root, "src", "io")) == head
    @test commit(gitdir) == head
    in_directory() do directory
        source = mkpath(joinpath(directory, "package", "src"))
        withenv("GIT_DIR" => nothing) do
            expected = try
                readchomp(pipeline(`git -C $source rev-parse HEAD`; stderr = devnull))
            catch
                "unknown"
            end
            @test commit(source) == expected
            withenv("GIT_DIR" => gitdir) do
                @test commit(source) == head
            end
            # A source directory may become a checkout within a single run.
            write(joinpath(directory, ".git"), "gitdir: $gitdir\n")
            @test commit(source) == head
            @test commit(source) == readchomp(`git -C $source rev-parse HEAD`)
        end
    end
end

@testset "Model types identify the backend without loading a device extension" begin
    for model in (
        CUDAHybridStepper,
        CUDACAMCLStepper,
        CUDAAxialOpenHall,
        CUDAElectrostaticStepper,
        CUDAToroidalSolidElectrostatic,
        CUDAImplicitElectrostaticStepper,
        CUDAImplicitEMPICStepper,
        CUDAImplicitYeeEMPICStepper,
        CUDAYeeEMStepper,
        CUDAAdaptiveMaxwellStepper,
        CUDASlabGyrokineticPIC,
        CUDAMPIElectrostaticStepper,
    )
        @test HybridPlasmaPIC._archive_backend(model) == "CUDA"
    end
    for model in
        (MetalElectrostaticStepper, MetalMaxwellVacuum, MetalYeeEMStepper, MetalHybridStepper)
        @test HybridPlasmaPIC._archive_backend(model) == "Metal"
    end
    for (model, backend) in ((CUDAAdaptiveMaxwellStepper, "CUDA"), (MetalMaxwellVacuum, "Metal"))
        @test HybridPlasmaPIC._capture_metadata(model; rng_seed = 0).backend == backend
    end
end

@testset "A container returns its state, and damage is reported" begin
    in_directory() do directory
        path, meta = joinpath(directory, "run"), capture_metadata(; rng_seed = 1)
        shared = [1.0, 2.0]
        state = (a = shared, b = shared, time = 0.5)
        @test save_run(path, state, meta) == path
        loaded = load_run(path)
        @test loaded.schema == CHECKPOINT_SCHEMA_VERSION == 4
        @test loaded.meta == meta
        @test loaded.state == state
        @test loaded.state.a === loaded.state.b

        container = deserialize(path)
        flipped = copy(container.state)
        flipped[end] ⊻= 0x01
        for (message, damaged) in (
            "not a valid run container" => 7,
            "not a valid run container" => Base.structdiff(container, (; checksum = 0)),
            "schema version 3" => merge(container, (; schema = 3)),
            "not a RunMetadata record" => merge(container, (; meta = "none")),
            "not a SHA-256 digest string" => merge(container, (; checksum = 0)),
            "not a serialized byte vector" => merge(container, (; state)),
            "checksum mismatch" => merge(container, (; state = flipped)),
        )
            serialize(path, damaged)
            @test_throws message load_run(path)
        end
    end
end
