using HybridPlasmaPIC, Test
using Dates
using Serialization

_sha256_hex(s) = s isa AbstractString && occursin(r"^[0-9a-f]{64}$", s)

@testset "RunMetadata / capture_metadata" begin
    before = Dates.unix2datetime(time())
    meta = capture_metadata(;
        rng_seed = 12345,
        normalization = "Omega_ci",
        filter_desc = "binomial(2)",
        boundary_desc = "periodic",
        diagnostic_desc = "energy+spectra",
    )
    after = Dates.unix2datetime(time())
    @test meta isa RunMetadata
    @test meta.julia_version == string(VERSION)
    @test !isempty(meta.git_commit)            # "unknown" or a real SHA, never empty
    @test meta.rng_seed == 12345
    @test meta.normalization == "Omega_ci"
    @test meta.filter_desc == "binomial(2)"
    @test meta.boundary_desc == "periodic"
    @test meta.diagnostic_desc == "energy+spectra"
    @test meta.rank_layout == "serial;ranks=1;dims=(1);coords=(0);periodic=false"
    # Project.toml exists in this repo, so project_hash must be a digest.
    @test _sha256_hex(meta.project_hash)
    @test meta.manifest_hash == "absent" || _sha256_hex(meta.manifest_hash)
    # Auto timestamp is the current UTC time.
    @test endswith(meta.timestamp, "Z")
    parsed = DateTime(chop(meta.timestamp; tail = 1), dateformat"yyyy-mm-ddTHH:MM:SS")
    @test before - Second(1) <= parsed <= after + Second(1)

    # Defaults; explicit timestamp and rank layout are stored verbatim.
    layout = "mpi;ranks=4;dims=(2,2);coords=(1,0);periodic=(true,false)"
    stamp = "2026-06-25T00:00:00Z"
    meta2 = capture_metadata(; rng_seed = -7, timestamp = stamp, rank_layout = layout)
    @test meta2.normalization == "Omega_ci"
    @test meta2.filter_desc == "" && meta2.boundary_desc == "" && meta2.diagnostic_desc == ""
    @test meta2.rng_seed == -7
    @test meta2.timestamp == stamp
    @test meta2.rank_layout == layout

    @test_throws ArgumentError capture_metadata(; rng_seed = big(typemax(Int)) + 1)
    @test_throws ArgumentError capture_metadata(; rng_seed = big(typemin(Int)) - 1)
    @test CHECKPOINT_SCHEMA_VERSION == 4
end

@testset "save_run / load_run round-trip (storage-order independent bytes)" begin
    meta = capture_metadata(; rng_seed = 999, filter_desc = "none")
    shared = collect(1.0:12.0)
    state = (
        B = [randn(4, 4) for _ = 1:3],
        E = (zeros(4, 4), ones(4, 4), fill(2.0, 4, 4)),
        time = 3.5,
        step = 42,
        label = "shock_run",
        table = Dict(i => i^2 for i = 1:300),
        members = Set(string(i) for i = 1:300),
        shared = shared,
        alias = shared,
    )
    mktemp() do path, io
        close(io)
        @test save_run(path, state, meta) == path
        container = deserialize(path)
        @test container.checksum isa String
        @test _sha256_hex(container.checksum)
        loaded = load_run(path)
        @test loaded.schema == CHECKPOINT_SCHEMA_VERSION
        @test all(f -> getfield(loaded.meta, f) == getfield(meta, f), fieldnames(RunMetadata))
        @test loaded.state == state
        @test loaded.state.shared === loaded.state.alias
    end
end

@testset "save_run / load_run checksum survives process boundary" begin
    project = Base.active_project()
    project === nothing && error("checksum subprocess test requires an active project")
    project_dir = dirname(project)
    package_file = realpath(pathof(HybridPlasmaPIC))
    function run_julia(script, path)
        julia = Base.julia_cmd()
        run(`$julia --startup-file=no --project=$project_dir -e $script $path $package_file`)
    end
    writer = """
    using HybridPlasmaPIC
    realpath(pathof(HybridPlasmaPIC)) == ARGS[2] ||
        error("external writer loaded a different package source")
    meta = capture_metadata(; rng_seed = 17, timestamp = "2026-06-28T00:00:00Z")
    state = (a = Dict(i => string(i) for i = 1:300), label = "external", step = 11)
    save_run(ARGS[1], state, meta)
    """
    reader = """
    using HybridPlasmaPIC
    realpath(pathof(HybridPlasmaPIC)) == ARGS[2] ||
        error("external reader loaded a different package source")
    loaded = load_run(ARGS[1])
    loaded.state == (a = Set(string(i) for i = 1:300), label = "current", step = 12) ||
        error("external load_run saw the wrong state")
    loaded.meta.rng_seed == 18 || error("external load_run saw the wrong metadata")
    """
    mktemp() do path, io
        close(io)
        run_julia(writer, path)
        loaded = load_run(path)
        external_state = (a = Dict(i => string(i) for i = 1:300), label = "external", step = 11)
        @test loaded.state == external_state
        @test loaded.meta.rng_seed == 17

        current_state = (a = Set(string(i) for i = 1:300), label = "current", step = 12)
        save_run(path, current_state, capture_metadata(; rng_seed = 18))
        run_julia(reader, path)
    end
end

@testset "load_run rejects malformed, stale and corrupted containers" begin
    meta = capture_metadata(; rng_seed = 5)
    mktemp() do path, io
        close(io)
        serialize(path, "not a container")
        @test_throws ErrorException load_run(path)

        save_run(path, (a = [1.0, 2.0],), meta)
        container = deserialize(path)
        serialize(path, merge(container, (schema = 3,)))  # older schema
        @test_throws ErrorException load_run(path)
        serialize(path, merge(container, (meta = (not = "metadata",),)))
        @test_throws ErrorException load_run(path)
        serialize(path, merge(container, (state = (a = [1.0, 2.0],),)))  # not serialized bytes
        @test_throws ErrorException load_run(path)

        # Bytes are verified before deserialization.
        container.state[1] ⊻= 0xff
        serialize(path, container)
        err = try
            load_run(path)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("checksum mismatch", sprint(showerror, err))
    end
end

@testset "SubString path/checksum preserve payload identity" begin
    meta = capture_metadata(; rng_seed = 31)
    shared = Any[]
    push!(shared, shared)
    state = (values = (Int8(-7), -0.0, NaN), shared = shared, alias = shared)
    mktempdir() do dir
        path = joinpath(dir, "archive.bin")
        save_run(path, state, meta)
        container = deserialize(path)
        serialize(path, merge(container, (checksum = SubString("!" * container.checksum, 2),)))
        loaded = load_run(SubString("!" * path, 2))
        @test isequal(loaded.state.values, state.values)
        @test loaded.state.shared === loaded.state.alias
        @test only(loaded.state.shared) === loaded.state.shared
        @test all(f -> getfield(loaded.meta, f) == getfield(meta, f), fieldnames(RunMetadata))
        @test deserialize(path).state == container.state
    end
end
