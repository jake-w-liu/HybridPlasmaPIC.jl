# A saved file appears complete or not at all, whatever fails while it is written.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization

const H = HybridPlasmaPIC

# A file on a full disk: `flush` or `close` cannot empty the buffer and fails some times.
mutable struct FullDisk <: IO
    const file::IOStream
    const failing::Function
    failures::Int
end
function attempt(operation, io)
    operation === io.failing && io.failures > 0 || return operation(io.file)
    io.failures -= 1
    error("disk full")
end
Base.flush(io::FullDisk) = attempt(flush, io)
Base.close(io::FullDisk) = attempt(close, io)
Base.isopen(io::FullDisk) = isopen(io.file)
Base.stat(io::FullDisk) = stat(io.file)
Base.unsafe_write(io::FullDisk, bytes::Ptr{UInt8}, n::UInt) = unsafe_write(io.file, bytes, n)

@testset "A failure leaves the old file and no unfinished one" begin
    in_directory() do directory
        path = joinpath(directory, "saved")
        write(path, "old")
        # Write "new" and let `disturb!` change the unfinished file before it is published.
        function publish(disturb!; stream = identity)
            unfinished, file = mktemp(directory; cleanup = false)
            H._publish_serialized(path, unfinished, stream(file), 0o640) do io
                write(io, "new")
                disturb!(unfinished)
            end
        end
        for (message, disturb!, stream) in (
            ("cannot be saved", _ -> error("cannot be saved"), identity),
            ("disk full", identity, io -> FullDisk(io, flush, 1)),
            ("disk full", identity, io -> FullDisk(io, close, 1)),
            (["disk full", "1 more exception"], identity, io -> FullDisk(io, close, 2)),
            ("missing or has been replaced", rm, identity),
        )
            @test_throws message publish(disturb!; stream)
            @test readdir(directory) == ["saved"]
            @test read(path, String) == "old"
        end
        publish(identity)
        @test readdir(directory) == ["saved"]
        @test read(path, String) == "new"
        @test filemode(path) & 0o777 == 0o640

        # What has replaced the unfinished file belongs to someone else, so it is neither
        # published nor removed. The link leads to the unfinished file, which has only moved.
        moved = joinpath(directory, "moved")
        write(path, "old")
        for (content, replace!) in (
            "theirs" => name -> (rm(name); write(name, "theirs")),
            "new" => name -> (mv(name, moved); symlink(moved, name)),
        )
            place = Ref("")
            @test_throws ["missing or has been replaced", "1 more exception"] publish() do name
                place[] = name
                replace!(name)
            end
            @test read(place[], String) == content
            @test read(path, String) == "old"
        end
        # A file that the system no longer knows cannot be told from another one either.
        closed(io) = (close(io); io)
        @test_throws ["bad file", "1 more exception"] publish(identity; stream = closed)
    end
end

@testset "A path leads through links to its file, which keeps its permissions" begin
    in_directory() do directory
        cd(directory) do
            mkpath("far/nested")
            symlink("far/nested", "near")
            symlink("near/../file", "link") # This file is in `far`, the parent of `nested`.
            symlink(joinpath(directory, "link"), "chain")
            H._atomic_serialize("chain", 1)
            @test filemode("far/file") & 0o777 == 0o600
            chmod("far/file", 0o640)
            hardlink("far/file", "copy")
            H._atomic_serialize("near/../file", 2)
            @test filemode("far/file") & 0o777 == 0o640
            @test deserialize("far/file") == 2
            @test deserialize("copy") == 1
            @test readdir() == ["chain", "copy", "far", "link", "near"]
            @test readdir("far") == ["file", "nested"]
            @test islink("chain") && islink("link")

            symlink("ring", "loop")
            symlink("loop", "ring")
            check_inputs(
                "symbolic link cycle" => () -> H._atomic_serialize("loop", 3),
                "must be a regular file" => () -> H._atomic_serialize("far", 3),
                "no such file" => () -> H._atomic_serialize("absent/file", 3),
            )
            # The directory admits a new file, but nobody except the administrator may write
            # the old one.
            chmod("far/file", 0o440)
            Libc.geteuid() == 0 || @test_throws "denied" H._atomic_serialize("far/file", 3)
            @test deserialize("far/file") == 2
        end
    end
end
