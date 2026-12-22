# The parts of the MPI layer that one rank can show. test/mpi holds the programs that need
# several ranks.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport
import MPI

const H = HybridPlasmaPIC

@testset "MPI starts once and shares ranks evenly between the axes" begin
    ensure_mpi_initialized!()
    ensure_mpi_initialized!()
    @test mpi_initialized()
    @test (mpi_comm_size(MPI.COMM_SELF), mpi_comm_rank(MPI.COMM_SELF)) == (1, 0)
    @test mpi_dims_create(12, 2) == (4, 3)
    @test mpi_dims_create(12, 3) == (3, 2, 2)
    # MPI counts with 32 bits.
    beyond = Int64(typemax(Cint)) + 1
    check_inputs(
        "nranks must be a positive integer" => () -> mpi_dims_create(0, 2),
        "D must be a positive integer" => () -> mpi_dims_create(2, 0),
        "MPI rank count exceeds Cint" => () -> mpi_dims_create(beyond, 1),
        "MPI dimension count exceeds Cint" => () -> mpi_dims_create(1, beyond),
    )
end

@testset "The environment decides about direct device transport" begin
    for (cuda, rocm) in ((true, false), (false, true), (false, false))
        withenv("JULIA_MPI_HAS_CUDA" => cuda, "JULIA_MPI_HAS_ROCM" => rocm) do
            status = gpu_aware_mpi_status()
            @test (status.cuda, status.rocm, status.enabled) == (cuda, rocm, cuda || rocm)
            @test status.source === :mpi
            @test startswith(status.reason, "MPI reports $(cuda || rocm ? "" : "no ")GPU-aware")
        end
    end
    withenv("JULIA_MPI_HAS_CUDA" => "maybe") do
        status = gpu_aware_mpi_status(; initialize = false)
        @test !status.cuda && occursin("cuda_error=", status.reason)
    end
end

@testset "A buffer with gaps travels as a dense copy" begin
    device = GPUAwareMPIStatus(true, true, true, :test, "every transport")
    dense = [1.0, 2.0]
    plan = prepare_mpi_buffer(dense; status = device, intent = :recv)
    @test plan.buffer === plan.original === dense && !plan.used_host_staging
    @test finish_mpi_buffer!(plan) === dense
    # Two rows of a matrix are not contiguous, so no transport takes them directly.
    for intent in (:send, :recv, :sendrecv, :inplace)
        matrix = [1 4; 2 5; 3 6]
        rows = view(matrix, 1:2, :)
        plan = prepare_mpi_buffer(rows; status = device, intent)
        @test plan.buffer isa Matrix && plan.buffer == [1 4; 2 5]
        plan.buffer .= 0
        @test finish_mpi_buffer!(plan) === rows
        @test matrix == (intent === :send ? [1 4; 2 5; 3 6] : [0 0; 0 0; 3 6])
    end
    check_inputs(
        "MPI buffer intent must be" => () -> prepare_mpi_buffer(dense; intent = :get),
        "do not match staging axes" => () -> copy_from_host_staging!(zeros(3), zeros(2)),
    )
end

@testset "Byte offsets stay within the 32-bit range of MPI" begin
    full = Int(typemax(Cint))
    @test H._mpi_byte_displacements([3, 0, 4]) == ([0, 0, 3], 7)
    # Only the start of a chunk has to fit, and an empty chunk has no start.
    @test H._mpi_byte_displacements([full, 5, 0]) == ([0, full, 0], full + 5)
    check_inputs(
        "byte displacement exceeds Cint" => () -> H._mpi_byte_displacements([full, 5, 1]),
        "byte payload exceeds Cint" => () -> H._mpi_byte_displacements([full + 1]),
    )
end

@testset "A checkpoint of another run is refused" begin
    ctx = create_cartesian_communicator(LogicalRankLayout((1,)); comm = MPI.COMM_SELF)
    g = FourierGrid((4,), (1.0,))
    st = HybridStepper(g, HybridModel(IsothermalElectrons(0.1)), CIC(), 1)
    ps = ParticleSet{1,Float64}(1)
    st.time[] = 1.0
    mktempdir() do directory
        path = save_mpi_checkpoint(directory, st, ps, ctx)
        manifest = deserialize(path)
        rank_path = joinpath(directory, manifest.generation, only(manifest.rank_files))
        state = deserialize(rank_path)
        load() = load_mpi_checkpoint!(st, ps, directory, ctx)
        for (message, changed) in (
            "schema 1 ≠ 2" => (; schema = 1),
            "dimension 2 ≠ 1" => (; D = 2),
            "eltype Float32" => (; T = Float32),
            "grid (5,)" => (; ncell = (5,)),
            "box lengths (2.0,)" => (; L = (2.0,)),
            "rank grid (2,)" => (; ranks = (2,)),
            "periodicity (false,)" => (; periodic = (false,)),
            "rank count 2" => (; nranks = 2),
            "has 0 rank files" => (; rank_files = ()),
            "must be strings" => (; rank_files = (1,)),
            "must be nonempty" => (; rank_files = ("",)),
            "must be relative" => (; rank_files = ("../rank_000001.ser",)),
            "invalid MPI checkpoint generation" => (; generation = "elsewhere"),
        )
            serialize(path, merge(manifest, changed))
            @test_throws message load()
        end
        serialize(path, Base.structdiff(manifest, (; schema = 0)))
        @test_throws "manifest is missing fields: schema" load()
        serialize(path, "manifest")
        @test_throws "not a valid container" load()
        # A save removes the files of the checkpoint that it replaces. So it refuses to start
        # when the package did not name them, or when they lie behind a link.
        save() = save_mpi_checkpoint(directory, st, ps, ctx)
        serialize(path, merge(manifest, (; rank_files = ("notes.txt",))))
        @test_throws "noncanonical rank files" save()
        serialize(path, manifest)
        generation = joinpath(directory, manifest.generation)
        mv(generation, joinpath(directory, "elsewhere"))
        symlink(joinpath(directory, "elsewhere"), generation)
        @test_throws "must not be a symbolic link" save()
        rm(generation)
        mv(joinpath(directory, "elsewhere"), generation)

        for (message, changed) in (
            "schema 1 ≠ manifest 2" => (; mpi_schema = 1),
            "logical rank 2 ≠ 1" => (; logical_rank = 2),
            "size 2 ≠ 1" => (; mpi_size = 2),
            "layout (2,)" => (; layout_ranks = (2,)),
            "periodicity (false,)" => (; layout_periodic = (false,)),
            "time 2.0 ≠ manifest 1.0" => (; time = 2.0),
            "step 1 ≠ manifest 0" => (; step = 1, last_dt = 1.0),
        )
            serialize(rank_path, merge(state, changed))
            @test_throws message load()
        end
        serialize(rank_path, Base.structdiff(state, (; mpi_size = 0)))
        @test_throws "checkpoint is missing fields: mpi_size" load()
        serialize(rank_path, state)
        @test load() === st
    end
    free_mpi_communicator!(ctx)
end

@testset "Electrons with their own transport stay on one process" begin
    ctx = create_cartesian_communicator(LogicalRankLayout((1,)); comm = MPI.COMM_SELF)
    g, ps = FourierGrid((4,), (1.0,)), ParticleSet{1,Float64}(1)
    for electrons in (TransportElectrons(5 / 3), EvolvingCGLElectrons())
        st = HybridStepper(g, HybridModel(electrons), CIC(), 1)
        check_inputs(
            "supports serial HybridStepper only" => () -> mpi_init!(st, ps, ctx),
            "supports serial HybridStepper only" => () -> mpi_step!(st, ps, ctx, 0),
            "supports serial HybridStepper only" =>
                () -> save_mpi_checkpoint("unused", st, ps, ctx),
            "supports serial HybridStepper only" =>
                () -> load_mpi_checkpoint!(st, ps, "unused", ctx),
        )
    end
    free_mpi_communicator!(ctx)
end
