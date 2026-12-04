using HybridPlasmaPIC, Test
using Serialization

@testset "write_field / read_field round-trip" begin
    # Exact (bit-for-bit) round-trip for 1D/2D/3D, empty and 0-dim arrays, an
    # Int matrix (converted to Float64), a non-contiguous view and special values.
    function roundtrip(A)
        mktemp() do path, io
            close(io)
            @test write_field(path, A) == path
            return read_field(path)
        end
    end
    for A in (randn(17), randn(5, 8), randn(3, 4, 5), Float64[], reshape([42.0]))
        B = roundtrip(A)
        @test B isa Array{Float64,ndims(A)}
        @test size(B) == size(A) && B == A
    end
    Ai = reshape(collect(1:12), 3, 4)
    B = roundtrip(Ai)
    @test eltype(B) === Float64 && B == Float64.(Ai)
    v = @view randn(6, 6)[2:5, 1:3]
    @test roundtrip(v) == Array(v)
    sp = [Inf, -Inf, 0.0, -0.0, 1e-300, 1e300, NaN]
    B = roundtrip(sp)
    @test isequal(B, sp) && signbit(B[4])     # -0.0 sign bit and NaN preserved
end

@testset "read_field rejects malformed headers before allocation" begin
    function read_error(path)
        try
            read_field(path)
        catch e
            return e
        end
        return nothing
    end
    function write_header(path, dimensions, sizes)
        open(path, "w") do io
            write(io, b"HPSTDFLD")
            write(io, UInt8(1))
            write(io, dimensions)
            write(io, sizes)
        end
    end
    mktemp() do path, io
        close(io)
        # Truncated data: a short corrupt file must not allocate the declared 8 MB field.
        write_header(path, Int64(1), Int64[1_000_000])
        @test read_error(path) isa ErrorException
        @test (@allocated read_error(path)) < 100_000
        # Truncated dimensions, overflowing extent, too few dimensions, negative size.
        for (dimensions, sizes) in (
            (typemax(Int64), Int64[]),
            (Int64(2), [typemax(Int64), Int64(2)]),
            (Int64(2), [Int64(2)]),
            (Int64(1), [Int64(-1)]),
        )
            write_header(path, dimensions, sizes)
            @test_throws ErrorException read_field(path)
        end
        # Incomplete fixed header (magic only; one byte short) and bad magic.
        for bytes in (
            Vector{UInt8}(b"HPSTDFLD"),
            vcat(b"HPSTDFLD", UInt8(1), zeros(UInt8, 7)),
            Vector{UInt8}("not a field dump at all, definitely > 8 bytes"),
        )
            write(path, bytes)
            @test_throws ErrorException read_field(path)
        end
    end
end

@testset "async_save returns a Task and snapshots state at call time" begin
    state = (a = fill(1.0, 100_000), nested = ([3.0, 4.0],), t = 1.25, step = 9, tag = "async")
    expected = deepcopy(state)
    mktemp() do path, io
        close(io)
        task = async_save(path, state)
        @test task isa Task
        fill!(state.a, 2.0)
        state.nested[1][1] = -7.0
        wait(task)
        @test istaskdone(task)
        @test deserialize(path) == expected
    end
end

@testset "capture_metadata backend/hardware fields" begin
    meta = capture_metadata(; rng_seed = 1)
    @test meta.backend == "CPU"
    # hardware encodes the logical thread count via the documented " x<N>" tail.
    @test occursin(" x$(Sys.CPU_THREADS)", meta.hardware)
    # Every field (including backend/hardware) survives the save_run/load_run round-trip.
    mktemp() do path, io
        close(io)
        save_run(path, (a = [1.0, 2.0], n = 3), meta)
        loaded = load_run(path)
        for f in fieldnames(RunMetadata)
            @test getfield(loaded.meta, f) == getfield(meta, f)
        end
    end
end
