# Field files in a simple binary format and in HDF5, and output in the background.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization
import HDF5

const BLOCK = reshape(collect(1.0:30.0), 6, 5)

@testset "A field file returns every value bit for bit" begin
    in_directory() do directory
        path = joinpath(directory, "field")
        for A in (
            [0.0, -0.0, Inf, -Inf, NaN, nextfloat(0.0), floatmax()],
            reshape(BLOCK, 3, 2, 5),
            view(BLOCK, 2:3:5, 4:-1:2),
            zeros(0, 3),
            fill(42.0),
            [1 2; 3 4],
        )
            @test write_field(path, A) == path
            B = read_field(path)
            @test B isa Array{Float64,ndims(A)}
            @test isequal(B, A)
        end
        # Programs in other languages rely on this order of the bytes.
        write_field(path, [1.5 2.5])
        numbers = [reinterpret(UInt8, [2, 1, 2]); reinterpret(UInt8, [1.5, 2.5])]
        @test read(path) == [b"HPSTDFLD"; 0x01; numbers]
    end
end

@testset "A damaged field file is refused before its data are read" begin
    in_directory() do directory
        path = joinpath(directory, "field")
        header(numbers...; version = 0x01) =
            [b"HPSTDFLD"; version; reinterpret(UInt8, Int[numbers...])]
        for (message, bytes) in (
            "truncated header" => header(),
            "bad magic" => [b"HPSTDFLE"; header(0)[9:end]],
            "unsupported format version 2" => header(0; version = 0x02),
            "corrupt ndims=-1" => header(-1),
            "truncated dimensions" => header(2, 1),
            "corrupt size -1 (dim 2)" => header(2, 1, -1),
            "truncated data" => header(0),
            "truncated data" => header(1, 1),
            "truncated data" => header(2, 2, typemax(Int), 1.5), # The product overflows.
        )
            write(path, bytes)
            @test_throws message read_field(path)
        end
    end
end

struct Unsavable end
Serialization.serialize(::Serialization.AbstractSerializer, ::Unsavable) = error("not savable")

@testset "Output in the background saves the state of the call" begin
    in_directory() do directory
        path, state = joinpath(directory, "state"), (values = [1.0, 2.0], label = "first")
        task = async_save(path, state)
        state.values[1] = 5
        wait(task)
        @test deserialize(path) == (values = [1.0, 2.0], label = "first")
        @test_throws "not savable" wait(async_save(path, Unsavable()))
        @test deserialize(path).label == "first"
    end
end

@testset "HDF5 datasets keep the type and the order of the elements" begin
    in_directory() do directory
        path, fields = joinpath(directory, "fields.h5"),
        (
            BLOCK,
            view(BLOCK, :, 2:4),
            view(BLOCK, 2:4, 2:4), # with gaps between its columns
            view(BLOCK, 1:2:5, :), # with gaps between its rows
            transpose(BLOCK),
            complex.(BLOCK, -BLOCK),
            zeros(Float32, 0, 3),
        )
        for (i, A) in enumerate(fields)
            @test write_field_hdf5(path, "fields/$i", A) == path
        end
        for (i, A) in enumerate(fields)
            B = read_field_hdf5(path, "fields/$i")
            @test eltype(B) == eltype(A)
            @test B == A
        end
        @test_throws "absent" read_field_hdf5(path, "absent")
        # An array without gaps is written from where it is.
        buffer = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICIOExt)._field_write_buffer
        @test buffer(fields[2]) === fields[2]
    end
end
